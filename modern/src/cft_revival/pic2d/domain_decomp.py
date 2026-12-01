"""1D axial (``z``) slab domain decomposition and multi-GPU NCCL transport primitives.

Provides exact, conservative domain decomposition along the axial coordinate
``z`` for multi-GPU / NCCL scaling of Open-CFT PIC2D and 3D azimuthal PIC
(4x/8x H100 and multi-GPU node ready):

* :class:`DomainDecompConfig`: frozen, validated configuration dataclass with
  ``to_dict`` / ``from_dict`` serialization.
* :class:`CommunicatorBackend`: clean transport abstraction supporting both
  host NumPy arrays and zero-copy GPU device buffers (Warp CUDA arrays via
  ``wp.to_torch`` / DLPack / ``__cuda_array_interface__``, PyTorch CUDA
  tensors, and CuPy device arrays):

  - :class:`LocalInMemoryCommunicator`: deterministic single-process multi-rank
    transport backend with explicit copy semantics, GPU-to-GPU Warp copies, and
    transfer telemetry.
  - :class:`NCCLCommunicator` (alias :class:`NCCLCommunicatorStub`): production
    PyTorch-distributed (``nccl`` / ``gloo``) and CuPy-NCCL transport backend
    with zero-copy GPUDirect device-to-device halo exchange, two-phase
    count + packed variable-length particle migration, and global reductions
    (``allreduce_sum_device``, ``allreduce_max_device``).
  - :func:`create_communicator` / :func:`discover_comm_backends`: automatic
    backend discovery selecting real NCCL on multi-GPU Linux nodes, Gloo for
    multi-process CPU/Windows runs, and :class:`LocalInMemoryCommunicator` for
    in-process execution.

* :class:`AxialDomainDecomposition`: partitions the ``nz`` axial cells into
  ``num_ranks`` contiguous non-empty slabs defined by integer split planes
  ``z_splits = (0, j_1, ..., j_{P-1}, nz)``, with:

  - exact canonical node ownership (every global node ``j in 0..nz`` has a
    unique owner rank; zero double-counting, zero gaps);
  - nearest-neighbor ghost-cell field synchronization (``exchange_field_halos``
    and device-side ``exchange_field_halos_device``) for both 2D
    ``(nr+1, local_nz)`` and 3D ``(nr+1, local_nz, n_theta)`` arrays;
  - exact additive charge-halo folding (``fold_charge_halos`` and
    ``fold_charge_halos_device``) matching single-rank global deposition to
    machine precision;
  - exact particle migration router (``migrate_particles`` and two-phase device
    ``exchange_particles_device``) conserving total particle count, charge, and
    momentum bit-for-bit across arbitrary rank jumps;
  - dynamic histogram-based load balancing (``rebalance_splits`` /
    ``rebalance_and_migrate``) minimizing maximum per-rank particle load.

* :class:`DistributedPoissonSolver` & :class:`DistributedAzimuthalPoisson3D`:
  distributed parallel 2D and 3D cylindrical Poisson solvers supporting exact
  axial Schur-complement direct condensation (``method="schur"``) and
  halo-coupled symmetric Additive-Schwarz PCG (``method="schwarz_pcg"``) with
  ``< 1e-12`` parity against single-rank reference solves across 2/4/8+ ranks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from importlib.util import find_spec
from math import isfinite, sqrt
from numbers import Real
import os
import sys
import time
from typing import Any, Literal

import numpy as np
from scipy import sparse
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse.linalg import SuperLU, splu

from .azimuthal_3d import (
    FIXED_POINT_SCALE as FIXED_POINT_SCALE_3D,
    AzimuthalModeConfig,
    _mode_mass_array,
    _permittivity_weighted_volume,
    _trilinear_indices_and_weights,
)
from .kernels import FIXED_POINT_SCALE as FIXED_POINT_SCALE_2D
from .kernels import bilinear_weights
from .mesh import MeshMasks
from .models import (
    BoundaryPotentials,
    Grid2D,
    ParticleArrays,
    PIC2DConvergenceError,
    PIC2DDeviceError,
    PIC2DValidationError,
    Species2D,
)
from .poisson import (
    boundary_potential_array,
    modified_conductances,
)


def _integer(name: str, value: object, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise PIC2DValidationError(f"{name} must be an integer")
    converted = int(value)
    if converted < minimum:
        raise PIC2DValidationError(f"{name} must be >= {minimum}")
    return converted


def _nonnegative(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise PIC2DValidationError(f"{name} must be a real scalar")
    converted = float(value)
    if not isfinite(converted) or converted < 0.0:
        raise PIC2DValidationError(f"{name} must be finite and non-negative")
    return converted


@dataclass(frozen=True, slots=True)
class DomainDecompConfig:
    """Configuration for 1D axial domain decomposition across ``num_ranks`` devices."""

    num_ranks: int = 1
    axis: Literal["z"] = "z"
    halo_cells: int = 2
    balance_interval_steps: int = 200

    def __post_init__(self) -> None:
        num_ranks = _integer("num_ranks", self.num_ranks, 1)
        if self.axis != "z":
            raise PIC2DValidationError("only axial ('z') domain decomposition is supported")
        halo_cells = _integer("halo_cells", self.halo_cells, 1)
        balance_interval = _integer("balance_interval_steps", self.balance_interval_steps, 1)
        object.__setattr__(self, "num_ranks", num_ranks)
        object.__setattr__(self, "halo_cells", halo_cells)
        object.__setattr__(self, "balance_interval_steps", balance_interval)

    def to_dict(self) -> dict[str, object]:
        return {
            "num_ranks": self.num_ranks,
            "axis": self.axis,
            "halo_cells": self.halo_cells,
            "balance_interval_steps": self.balance_interval_steps,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "DomainDecompConfig":
        if not isinstance(data, Mapping):
            raise PIC2DValidationError("DomainDecompConfig.from_dict expects a mapping")
        allowed = {"num_ranks", "axis", "halo_cells", "balance_interval_steps"}
        unknown = set(data.keys()) - allowed
        if unknown:
            raise PIC2DValidationError(f"unknown DomainDecompConfig keys: {sorted(unknown)}")
        return cls(
            num_ranks=data.get("num_ranks", 1),  # type: ignore[arg-type]
            axis=data.get("axis", "z"),  # type: ignore[arg-type]
            halo_cells=data.get("halo_cells", 2),  # type: ignore[arg-type]
            balance_interval_steps=data.get("balance_interval_steps", 200),  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# Zero-copy GPU / host buffer interop helpers (Warp, PyTorch, CuPy, NumPy)
# ---------------------------------------------------------------------------


def _is_warp_array(obj: object) -> bool:
    return (
        type(obj).__module__.startswith("warp")
        and hasattr(obj, "numpy")
        and hasattr(obj, "device")
        and hasattr(obj, "shape")
    )


def _is_torch_tensor(obj: object) -> bool:
    return (
        type(obj).__module__.startswith("torch")
        and hasattr(obj, "data_ptr")
        and hasattr(obj, "detach")
    )


def _is_cupy_array(obj: object) -> bool:
    return (
        type(obj).__module__.startswith("cupy")
        and hasattr(obj, "data")
        and hasattr(obj, "get")
    )


def _is_single_buffer(obj: object) -> bool:
    return (
        isinstance(obj, np.ndarray)
        or _is_warp_array(obj)
        or _is_torch_tensor(obj)
        or _is_cupy_array(obj)
        or hasattr(obj, "__dlpack__")
        or hasattr(obj, "__cuda_array_interface__")
    )


def _buffer_shape(buf: Any) -> tuple[int, ...]:
    return tuple(int(s) for s in buf.shape)


def _buffer_numpy_dtype(buf: Any) -> np.dtype[Any]:
    if isinstance(buf, np.ndarray) or _is_cupy_array(buf):
        return np.dtype(buf.dtype)
    if _is_warp_array(buf):
        import warp as wp  # type: ignore[import-not-found]

        return np.dtype(wp.dtype_to_numpy(buf.dtype))
    if _is_torch_tensor(buf):
        name = str(buf.dtype).replace("torch.", "")
        return np.dtype(name)
    return np.asarray(buf).dtype


def _buffer_nbytes(buf: Any) -> int:
    if isinstance(buf, np.ndarray) or _is_cupy_array(buf):
        return int(buf.nbytes)
    if _is_torch_tensor(buf):
        return int(buf.numel() * buf.element_size())
    if _is_warp_array(buf):
        shape = _buffer_shape(buf)
        count = 1
        for d in shape:
            count *= d
        return int(count * _buffer_numpy_dtype(buf).itemsize)
    return int(np.asarray(buf).nbytes)


def _buffer_to_numpy(buf: Any) -> np.ndarray:
    if isinstance(buf, np.ndarray):
        return np.ascontiguousarray(buf)
    if _is_warp_array(buf):
        return np.ascontiguousarray(buf.numpy())
    if _is_torch_tensor(buf):
        return np.ascontiguousarray(buf.detach().cpu().numpy())
    if _is_cupy_array(buf):
        return np.ascontiguousarray(buf.get())
    return np.ascontiguousarray(np.asarray(buf))


def _numpy_to_template_buffer(arr: np.ndarray, template: Any) -> Any:
    c_arr = np.ascontiguousarray(arr)
    if _is_warp_array(template):
        import warp as wp  # type: ignore[import-not-found]

        return wp.array(c_arr, dtype=template.dtype, device=template.device)
    if _is_torch_tensor(template):
        import torch  # type: ignore[import-not-found]

        return torch.as_tensor(c_arr, dtype=template.dtype, device=template.device)
    if _is_cupy_array(template):
        import cupy as cp  # type: ignore[import-not-found]

        return cp.asarray(c_arr, dtype=template.dtype)
    return c_arr


def _copy_device_buffer(buf: Any) -> Any:
    if _is_warp_array(buf):
        import warp as wp  # type: ignore[import-not-found]

        dst = wp.empty_like(buf)
        wp.copy(dst, buf)
        return dst
    if _is_torch_tensor(buf):
        return buf.clone().contiguous()
    if _is_cupy_array(buf):
        return buf.copy()
    return np.ascontiguousarray(buf).copy()


def _extract_axial_slice_device(buf: Any, start: int, stop: int) -> Any:
    if _is_warp_array(buf):
        import warp as wp  # type: ignore[import-not-found]

        view = buf[:, start:stop] if len(buf.shape) == 2 else buf[:, start:stop, :]
        dst = wp.empty(view.shape, dtype=buf.dtype, device=buf.device)
        wp.copy(dst, view)
        return dst
    if _is_torch_tensor(buf):
        return buf[:, start:stop, ...].contiguous()
    if _is_cupy_array(buf):
        import cupy as cp  # type: ignore[import-not-found]

        return cp.ascontiguousarray(buf[:, start:stop, ...])
    return np.ascontiguousarray(buf[:, start:stop, ...]).copy()


def _write_axial_slice_device(dst: Any, start: int, stop: int, src: Any) -> None:
    if _is_warp_array(dst):
        import warp as wp  # type: ignore[import-not-found]

        target = dst[:, start:stop] if len(dst.shape) == 2 else dst[:, start:stop, :]
        if _is_warp_array(src):
            wp.copy(target, src)
        else:
            tmp = wp.array(_buffer_to_numpy(src), dtype=dst.dtype, device=dst.device)
            wp.copy(target, tmp)
        return
    if _is_torch_tensor(dst):
        if _is_torch_tensor(src):
            dst[:, start:stop, ...].copy_(src.to(device=dst.device, dtype=dst.dtype))
        else:
            import torch  # type: ignore[import-not-found]

            dst[:, start:stop, ...].copy_(
                torch.as_tensor(_buffer_to_numpy(src), dtype=dst.dtype, device=dst.device)
            )
        return
    if _is_cupy_array(dst):
        if _is_cupy_array(src):
            dst[:, start:stop, ...] = src
        else:
            import cupy as cp  # type: ignore[import-not-found]

            dst[:, start:stop, ...] = cp.asarray(_buffer_to_numpy(src), dtype=dst.dtype)
        return
    dst[:, start:stop, ...] = _buffer_to_numpy(src)


def _zero_axial_slice_device(dst: Any, start: int, stop: int) -> None:
    if _is_warp_array(dst):
        import warp as wp  # type: ignore[import-not-found]

        view = dst[:, start:stop] if len(dst.shape) == 2 else dst[:, start:stop, :]
        zeros = wp.zeros(view.shape, dtype=dst.dtype, device=dst.device)
        wp.copy(view, zeros)
        return
    if _is_torch_tensor(dst):
        dst[:, start:stop, ...].zero_()
        return
    dst[:, start:stop, ...] = 0


def _add_axial_slice_device(dst: Any, start: int, stop: int, src: Any) -> None:
    if _is_warp_array(dst):
        # Perform addition preserving Warp array type & device.
        import warp as wp  # type: ignore[import-not-found]

        cur = dst[:, start:stop] if len(dst.shape) == 2 else dst[:, start:stop, :]
        cur_np = cur.numpy()
        src_np = _buffer_to_numpy(src)
        tmp = wp.array(cur_np + src_np, dtype=dst.dtype, device=dst.device)
        wp.copy(cur, tmp)
        return
    if _is_torch_tensor(dst):
        if _is_torch_tensor(src):
            dst[:, start:stop, ...].add_(src.to(device=dst.device, dtype=dst.dtype))
        else:
            import torch  # type: ignore[import-not-found]

            dst[:, start:stop, ...].add_(
                torch.as_tensor(_buffer_to_numpy(src), dtype=dst.dtype, device=dst.device)
            )
        return
    if _is_cupy_array(dst):
        if _is_cupy_array(src):
            dst[:, start:stop, ...] += src
        else:
            import cupy as cp  # type: ignore[import-not-found]

            dst[:, start:stop, ...] += cp.asarray(_buffer_to_numpy(src), dtype=dst.dtype)
        return
    dst[:, start:stop, ...] += _buffer_to_numpy(src)


def _buffer_to_torch_zero_copy(buf: Any, *, torch_mod: Any, target_device: Any) -> tuple[Any, bool]:
    """Convert a Warp/Torch/CuPy/DLPack/NumPy buffer into a contiguous torch Tensor.

    Returns ``(tensor, is_zero_copy)`` where ``is_zero_copy`` is ``True`` when no
    host<->device copy was required (direct ``wp.to_torch`` / ``torch.from_dlpack``
    / contiguous view).
    """

    target_dev = torch_mod.device(target_device)
    zero_copy = False

    if _is_torch_tensor(buf):
        t = buf
        zero_copy = t.is_contiguous() and t.device == target_dev
    elif _is_warp_array(buf):
        import warp as wp  # type: ignore[import-not-found]

        t = None
        if hasattr(wp, "to_torch"):
            try:
                t = wp.to_torch(buf)
                zero_copy = True
            except Exception:
                t = None
        if t is None and hasattr(buf, "__dlpack__") and hasattr(torch_mod, "from_dlpack"):
            try:
                t = torch_mod.from_dlpack(buf)
                zero_copy = True
            except Exception:
                t = None
        if t is None:
            t = torch_mod.from_numpy(np.ascontiguousarray(buf.numpy()))
            zero_copy = False
    elif hasattr(buf, "__dlpack__") and hasattr(torch_mod, "from_dlpack"):
        t = torch_mod.from_dlpack(buf)
        zero_copy = True
    else:
        arr = np.ascontiguousarray(np.asarray(buf))
        t = torch_mod.from_numpy(arr)
        zero_copy = target_dev.type == "cpu"

    if t.device != target_dev:
        t = t.to(device=target_dev)
        zero_copy = False
    if not t.is_contiguous():
        t = t.contiguous()
        zero_copy = False
    return t, zero_copy


def _torch_to_template_buffer(tensor: Any, template: Any) -> Any:
    """Wrap a torch Tensor back into the caller's container type (zero-copy when possible)."""

    if _is_torch_tensor(template):
        if tensor.device == template.device and tensor.dtype == template.dtype:
            return tensor
        return tensor.to(device=template.device, dtype=template.dtype)
    if _is_warp_array(template):
        import warp as wp  # type: ignore[import-not-found]

        tpl_is_cuda = "cuda" in str(template.device)
        if tensor.is_cuda == tpl_is_cuda and hasattr(wp, "from_torch"):
            try:
                return wp.from_torch(tensor.contiguous())
            except Exception:
                pass
        return wp.array(tensor.detach().cpu().numpy(), dtype=template.dtype, device=template.device)
    if _is_cupy_array(template):
        import cupy as cp  # type: ignore[import-not-found]

        if tensor.is_cuda:
            return cp.from_dlpack(tensor.contiguous())
        return cp.asarray(tensor.detach().cpu().numpy(), dtype=template.dtype)
    return np.ascontiguousarray(tensor.detach().cpu().numpy())


def _buffer_to_cupy_zero_copy(buf: Any, *, cp_mod: Any) -> tuple[Any, bool]:
    """Convert a Warp/Torch/CuPy/DLPack/NumPy buffer into a contiguous CuPy device array."""

    if _is_cupy_array(buf):
        if buf.flags.c_contiguous:
            return buf, True
        return cp_mod.ascontiguousarray(buf), False
    if _is_warp_array(buf) and "cuda" in str(buf.device):
        if hasattr(cp_mod, "from_dlpack") and hasattr(buf, "__dlpack__"):
            try:
                arr = cp_mod.from_dlpack(buf)
                return (arr, True) if arr.flags.c_contiguous else (cp_mod.ascontiguousarray(arr), False)
            except Exception:
                pass
        arr = cp_mod.asarray(buf)
        return (arr, True) if arr.flags.c_contiguous else (cp_mod.ascontiguousarray(arr), False)
    if hasattr(buf, "__cuda_array_interface__") or (_is_torch_tensor(buf) and buf.is_cuda):
        arr = cp_mod.from_dlpack(buf) if hasattr(buf, "__dlpack__") else cp_mod.asarray(buf)
        return (arr, True) if arr.flags.c_contiguous else (cp_mod.ascontiguousarray(arr), False)
    return cp_mod.asarray(np.ascontiguousarray(_buffer_to_numpy(buf))), False


def _cupy_to_template_buffer(cp_arr: Any, template: Any) -> Any:
    if _is_cupy_array(template):
        return cp_arr
    if _is_warp_array(template):
        import warp as wp  # type: ignore[import-not-found]

        if "cuda" in str(template.device) and hasattr(wp, "from_dlpack"):
            try:
                return wp.from_dlpack(cp_arr)
            except Exception:
                pass
        return wp.array(cp_arr.get(), dtype=template.dtype, device=template.device)
    if _is_torch_tensor(template):
        import torch  # type: ignore[import-not-found]

        if template.is_cuda:
            return torch.from_dlpack(cp_arr)
        return torch.as_tensor(cp_arr.get(), dtype=template.dtype, device=template.device)
    return np.ascontiguousarray(cp_arr.get())


def _numpy_dtype_to_torch(dtype: np.dtype[Any], torch_mod: Any) -> Any:
    mapping = {
        np.dtype(np.float64): torch_mod.float64,
        np.dtype(np.float32): torch_mod.float32,
        np.dtype(np.int64): torch_mod.int64,
        np.dtype(np.int32): torch_mod.int32,
        np.dtype(np.uint8): torch_mod.uint8,
        np.dtype(np.bool_): torch_mod.bool,
    }
    dt = np.dtype(dtype)
    if dt not in mapping:
        raise PIC2DValidationError(f"unsupported dtype for torch distributed transfer: {dt}")
    return mapping[dt]


def _numpy_dtype_to_nccl(dtype: np.dtype[Any], nccl_mod: Any) -> int:
    mapping = {
        np.dtype(np.float64): nccl_mod.NCCL_FLOAT64,
        np.dtype(np.float32): nccl_mod.NCCL_FLOAT32,
        np.dtype(np.int64): nccl_mod.NCCL_INT64,
        np.dtype(np.int32): nccl_mod.NCCL_INT32,
        np.dtype(np.uint8): nccl_mod.NCCL_UINT8,
    }
    dt = np.dtype(dtype)
    if dt not in mapping:
        raise PIC2DValidationError(f"unsupported dtype for CuPy NCCL transfer: {dt}")
    return int(mapping[dt])


class CommunicatorBackend(ABC):
    """Abstract collective and neighbor-exchange transport contract."""

    @property
    @abstractmethod
    def num_ranks(self) -> int:
        """Number of participating ranks in the communicator."""

    @property
    def world_size(self) -> int:
        """Alias for :attr:`num_ranks` matching MPI / ``torch.distributed`` terminology."""

        return self.num_ranks

    @property
    def rank(self) -> int:
        """Local rank index in ``0 .. num_ranks - 1`` (0 for single-process local backend)."""

        return 0

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Human-readable identifier of the transport backend."""

    @property
    def is_spmd(self) -> bool:
        """``True`` when each process holds a single rank (e.g. NCCL / Gloo process group)."""

        return False

    @abstractmethod
    def send_recv_neighbors(
        self,
        send_to_left: Sequence[np.ndarray | None],
        send_to_right: Sequence[np.ndarray | None],
    ) -> tuple[list[np.ndarray | None], list[np.ndarray | None]]:
        """Exchange neighbor buffers along the 1D rank chain.

        Returns ``(recv_from_left, recv_from_right)`` where
        ``recv_from_left[r]`` receives ``send_to_right[r - 1]`` and
        ``recv_from_right[r]`` receives ``send_to_left[r + 1]``.
        """

    @abstractmethod
    def alltoall_particles(
        self,
        outbound: Sequence[Mapping[int, Mapping[str, np.ndarray]]],
    ) -> list[dict[int, dict[str, np.ndarray]]]:
        """Route per-rank particle payloads ``outbound[src][dst]`` to ``inbound[dst][src]``."""

    @abstractmethod
    def allreduce_sum(self, arrays: Sequence[np.ndarray] | np.ndarray) -> np.ndarray:
        """Element-wise sum reduction across all ranks."""

    def allreduce_max(self, arrays: Sequence[np.ndarray] | np.ndarray) -> np.ndarray:
        """Element-wise max reduction across all ranks."""

        raise NotImplementedError("allreduce_max not implemented for this communicator")

    @abstractmethod
    def allgather_scalars(self, values: Sequence[float] | np.ndarray | float) -> np.ndarray:
        """Gather one scalar per rank into a 1-D float64 array of length ``num_ranks``."""

    def barrier(self) -> None:
        """Synchronize all participating ranks (no-op for local single-process backend)."""

    def send_recv_neighbors_device(
        self,
        send_left: Any,
        send_right: Any,
        *,
        recv_left_shape: tuple[int, ...] | None = None,
        recv_right_shape: tuple[int, ...] | None = None,
        dtype: np.dtype[Any] | type | None = None,
    ) -> tuple[Any, Any]:
        """Device-to-device neighbor exchange (GPUDirect / NCCL / Warp GPU copy)."""

        raise NotImplementedError("send_recv_neighbors_device not implemented for this communicator")

    def exchange_field_halos_device(
        self,
        local_fields: Any,
        slabs: Sequence["SubdomainSlab"],
        *,
        in_place: bool = False,
    ) -> Any:
        """Device-to-device halo exchange for 2D/3D field slabs."""

        raise NotImplementedError("exchange_field_halos_device not implemented for this communicator")

    def exchange_particles_device(
        self,
        outbound: Any,
        *,
        field_dtypes: Mapping[str, np.dtype[Any] | type] | None = None,
    ) -> Any:
        """Two-phase (counts + packed variable-length) device particle exchange."""

        raise NotImplementedError("exchange_particles_device not implemented for this communicator")

    def allreduce_sum_device(self, buffers: Any, *, in_place: bool = False) -> Any:
        """Device-side global SUM reduction across ranks (ECsim-MG / GMRES dot products)."""

        raise NotImplementedError("allreduce_sum_device not implemented for this communicator")

    def allreduce_max_device(self, buffers: Any, *, in_place: bool = False) -> Any:
        """Device-side global MAX reduction across ranks (CFL / residual / CFT telemetry)."""

        raise NotImplementedError("allreduce_max_device not implemented for this communicator")

    def stats(self) -> dict[str, object]:
        return {
            "backend": self.backend_name,
            "num_ranks": self.num_ranks,
            "rank": self.rank,
        }


class LocalInMemoryCommunicator(CommunicatorBackend):
    """Deterministic single-process multi-rank communicator for verification and CPU/single-GPU runs.

    Every transferred array is explicitly copied so send and receive buffers
    never alias, mirroring true distributed memory semantics.  When supplied
    Warp CUDA / PyTorch / CuPy device arrays, device-side methods perform direct
    device-to-device copies without host round-trips.
    """

    def __init__(self, num_ranks: int) -> None:
        self._num_ranks = _integer("num_ranks", num_ranks, 1)
        self.neighbor_exchanges: int = 0
        self.alltoall_calls: int = 0
        self.allreduce_calls: int = 0
        self.allgather_calls: int = 0
        self.bytes_transferred: int = 0
        self.device_transfers: int = 0
        self.zero_copy_transfers: int = 0

    @property
    def num_ranks(self) -> int:
        return self._num_ranks

    @property
    def backend_name(self) -> str:
        return "local_in_memory"

    def send_recv_neighbors(
        self,
        send_to_left: Sequence[np.ndarray | None],
        send_to_right: Sequence[np.ndarray | None],
    ) -> tuple[list[np.ndarray | None], list[np.ndarray | None]]:
        p = self._num_ranks
        if len(send_to_left) != p or len(send_to_right) != p:
            raise PIC2DValidationError(f"neighbor send lists must have length {p}")
        recv_from_left: list[np.ndarray | None] = [None] * p
        recv_from_right: list[np.ndarray | None] = [None] * p
        for r in range(p):
            if r > 0 and send_to_right[r - 1] is not None:
                buf = np.ascontiguousarray(send_to_right[r - 1]).copy()
                recv_from_left[r] = buf
                self.bytes_transferred += int(buf.nbytes)
            if r < p - 1 and send_to_left[r + 1] is not None:
                buf = np.ascontiguousarray(send_to_left[r + 1]).copy()
                recv_from_right[r] = buf
                self.bytes_transferred += int(buf.nbytes)
        self.neighbor_exchanges += 1
        return recv_from_left, recv_from_right

    def alltoall_particles(
        self,
        outbound: Sequence[Mapping[int, Mapping[str, np.ndarray]]],
    ) -> list[dict[int, dict[str, np.ndarray]]]:
        p = self._num_ranks
        if len(outbound) != p:
            raise PIC2DValidationError(f"outbound particle payloads must have length {p}")
        inbound: list[dict[int, dict[str, np.ndarray]]] = [{} for _ in range(p)]
        for src in range(p):
            for dst, fields in outbound[src].items():
                if not (0 <= dst < p):
                    raise PIC2DValidationError(f"invalid destination rank {dst} for num_ranks={p}")
                copied: dict[str, np.ndarray] = {}
                for key, arr in fields.items():
                    c = np.ascontiguousarray(arr).copy()
                    copied[key] = c
                    self.bytes_transferred += int(c.nbytes)
                inbound[dst][src] = copied
        self.alltoall_calls += 1
        return inbound

    def allreduce_sum(self, arrays: Sequence[np.ndarray] | np.ndarray) -> np.ndarray:
        if isinstance(arrays, np.ndarray) and self._num_ranks == 1:
            self.allreduce_calls += 1
            self.bytes_transferred += int(arrays.nbytes)
            return np.ascontiguousarray(arrays).copy()
        p = self._num_ranks
        if len(arrays) != p:
            raise PIC2DValidationError(f"allreduce_sum expects {p} arrays, got {len(arrays)}")
        first = np.asarray(arrays[0])
        acc = np.zeros_like(first)
        for arr in arrays:
            a = np.asarray(arr)
            if a.shape != first.shape:
                raise PIC2DValidationError("allreduce_sum input shapes must match across ranks")
            acc = acc + a
            self.bytes_transferred += int(a.nbytes)
        self.allreduce_calls += 1
        return acc

    def allreduce_max(self, arrays: Sequence[np.ndarray] | np.ndarray) -> np.ndarray:
        if isinstance(arrays, np.ndarray) and self._num_ranks == 1:
            self.allreduce_calls += 1
            self.bytes_transferred += int(arrays.nbytes)
            return np.ascontiguousarray(arrays).copy()
        p = self._num_ranks
        if len(arrays) != p:
            raise PIC2DValidationError(f"allreduce_max expects {p} arrays, got {len(arrays)}")
        first = np.asarray(arrays[0])
        acc = first.copy()
        self.bytes_transferred += int(first.nbytes)
        for arr in arrays[1:]:
            a = np.asarray(arr)
            if a.shape != first.shape:
                raise PIC2DValidationError("allreduce_max input shapes must match across ranks")
            acc = np.maximum(acc, a)
            self.bytes_transferred += int(a.nbytes)
        self.allreduce_calls += 1
        return acc

    def allgather_scalars(self, values: Sequence[float] | np.ndarray | float) -> np.ndarray:
        if isinstance(values, Real) and self._num_ranks == 1:
            arr = np.array([float(values)], dtype=np.float64)
        else:
            arr = np.asarray(values, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != self._num_ranks:
            raise PIC2DValidationError(f"allgather_scalars expects 1-D array of length {self._num_ranks}")
        self.allgather_calls += 1
        self.bytes_transferred += int(arr.nbytes) * self._num_ranks
        return arr.copy()

    def send_recv_neighbors_device(
        self,
        send_left: Any,
        send_right: Any,
        *,
        recv_left_shape: tuple[int, ...] | None = None,
        recv_right_shape: tuple[int, ...] | None = None,
        dtype: np.dtype[Any] | type | None = None,
    ) -> tuple[Any, Any]:
        del recv_left_shape, recv_right_shape, dtype
        p = self._num_ranks
        if p == 1 and (send_left is None or _is_single_buffer(send_left)):
            self.neighbor_exchanges += 1
            return None, None
        if len(send_left) != p or len(send_right) != p:
            raise PIC2DValidationError(f"neighbor send lists must have length {p}")
        recv_from_left: list[Any] = [None] * p
        recv_from_right: list[Any] = [None] * p
        for r in range(p):
            if r > 0 and send_right[r - 1] is not None:
                buf = _copy_device_buffer(send_right[r - 1])
                recv_from_left[r] = buf
                self.bytes_transferred += _buffer_nbytes(buf)
                self.device_transfers += 1
                if _is_warp_array(buf) or _is_torch_tensor(buf) or _is_cupy_array(buf):
                    self.zero_copy_transfers += 1
            if r < p - 1 and send_left[r + 1] is not None:
                buf = _copy_device_buffer(send_left[r + 1])
                recv_from_right[r] = buf
                self.bytes_transferred += _buffer_nbytes(buf)
                self.device_transfers += 1
                if _is_warp_array(buf) or _is_torch_tensor(buf) or _is_cupy_array(buf):
                    self.zero_copy_transfers += 1
        self.neighbor_exchanges += 1
        return recv_from_left, recv_from_right

    def exchange_field_halos_device(
        self,
        local_fields: Any,
        slabs: Sequence["SubdomainSlab"],
        *,
        in_place: bool = False,
    ) -> Any:
        p = self._num_ranks
        single_mode = p == 1 and _is_single_buffer(local_fields)
        if single_mode:
            return local_fields if in_place else _copy_device_buffer(local_fields)
        if len(local_fields) != p:
            raise PIC2DValidationError(f"exchange_field_halos_device expects {p} buffers, got {len(local_fields)}")
        out = [buf if in_place else _copy_device_buffer(buf) for buf in local_fields]
        if p == 1:
            return out

        send_to_left: list[Any] = [None] * p
        send_to_right: list[Any] = [None] * p
        for r in range(p):
            s = slabs[r]
            can_start_loc = s.left_halo
            can_end_loc = can_start_loc + s.canonical_node_count
            if r > 0:
                width_for_left = 1 + slabs[r - 1].right_halo
                send_to_left[r] = _extract_axial_slice_device(out[r], can_start_loc, can_start_loc + width_for_left)
            if r < p - 1:
                width_for_right = slabs[r + 1].left_halo
                send_to_right[r] = _extract_axial_slice_device(out[r], can_end_loc - width_for_right, can_end_loc)

        recv_from_left, recv_from_right = self.send_recv_neighbors_device(send_to_left, send_to_right)
        for r in range(p):
            s = slabs[r]
            if r > 0 and recv_from_left[r] is not None:
                _write_axial_slice_device(out[r], 0, s.left_halo, recv_from_left[r])
            if r < p - 1 and recv_from_right[r] is not None:
                can_end_loc = s.left_halo + s.canonical_node_count
                _write_axial_slice_device(out[r], can_end_loc, _buffer_shape(out[r])[1], recv_from_right[r])
        return out

    def exchange_particles_device(
        self,
        outbound: Any,
        *,
        field_dtypes: Mapping[str, np.dtype[Any] | type] | None = None,
    ) -> Any:
        del field_dtypes
        p = self._num_ranks
        if isinstance(outbound, Mapping):
            if p != 1:
                raise PIC2DValidationError(
                    f"LocalInMemoryCommunicator(num_ranks={p}) expects a length-{p} sequence for outbound"
                )
            self.alltoall_calls += 1
            return {}
        if len(outbound) != p:
            raise PIC2DValidationError(f"outbound particle payloads must have length {p}")
        # Phase 1: exchange count matrix (mirrors two-phase NCCL count exchange)
        count_matrix = np.zeros((p, p), dtype=np.int64)
        for src in range(p):
            for dst, fields in outbound[src].items():
                if not (0 <= dst < p):
                    raise PIC2DValidationError(f"invalid destination rank {dst} for num_ranks={p}")
                if fields:
                    first_arr = next(iter(fields.values()))
                    count_matrix[src, dst] = _buffer_shape(first_arr)[0]
        self.bytes_transferred += int(count_matrix.nbytes)

        # Phase 2: variable-length device buffer transfer
        inbound: list[dict[int, dict[str, Any]]] = [{} for _ in range(p)]
        for src in range(p):
            for dst, fields in outbound[src].items():
                if count_matrix[src, dst] == 0 and not fields:
                    continue
                copied: dict[str, Any] = {}
                for key, arr in fields.items():
                    c = _copy_device_buffer(arr)
                    copied[key] = c
                    self.bytes_transferred += _buffer_nbytes(c)
                    self.device_transfers += 1
                    if _is_warp_array(c) or _is_torch_tensor(c) or _is_cupy_array(c):
                        self.zero_copy_transfers += 1
                inbound[dst][src] = copied
        self.alltoall_calls += 1
        return inbound

    def allreduce_sum_device(self, buffers: Any, *, in_place: bool = False) -> Any:
        p = self._num_ranks
        if _is_single_buffer(buffers):
            if p != 1:
                raise PIC2DValidationError(
                    f"LocalInMemoryCommunicator(num_ranks={p}) expects {p} buffers for allreduce_sum_device"
                )
            self.allreduce_calls += 1
            self.bytes_transferred += _buffer_nbytes(buffers)
            return buffers if in_place else _copy_device_buffer(buffers)
        if len(buffers) != p:
            raise PIC2DValidationError(f"allreduce_sum_device expects {p} buffers, got {len(buffers)}")
        template = buffers[0]
        np_arrays = [_buffer_to_numpy(b) for b in buffers]
        acc = self.allreduce_sum(np_arrays)
        self.device_transfers += p
        res = _numpy_to_template_buffer(acc, template)
        if in_place:
            for b in buffers:
                if _is_warp_array(b):
                    import warp as wp  # type: ignore[import-not-found]

                    wp.copy(b, _numpy_to_template_buffer(acc, b))
                elif _is_torch_tensor(b):
                    b.copy_(_numpy_to_template_buffer(acc, b))
                elif _is_cupy_array(b):
                    b[...] = _numpy_to_template_buffer(acc, b)
                else:
                    b[...] = acc
        return res

    def allreduce_max_device(self, buffers: Any, *, in_place: bool = False) -> Any:
        p = self._num_ranks
        if _is_single_buffer(buffers):
            if p != 1:
                raise PIC2DValidationError(
                    f"LocalInMemoryCommunicator(num_ranks={p}) expects {p} buffers for allreduce_max_device"
                )
            self.allreduce_calls += 1
            self.bytes_transferred += _buffer_nbytes(buffers)
            return buffers if in_place else _copy_device_buffer(buffers)
        if len(buffers) != p:
            raise PIC2DValidationError(f"allreduce_max_device expects {p} buffers, got {len(buffers)}")
        template = buffers[0]
        np_arrays = [_buffer_to_numpy(b) for b in buffers]
        acc = self.allreduce_max(np_arrays)
        self.device_transfers += p
        res = _numpy_to_template_buffer(acc, template)
        if in_place:
            for b in buffers:
                if _is_warp_array(b):
                    import warp as wp  # type: ignore[import-not-found]

                    wp.copy(b, _numpy_to_template_buffer(acc, b))
                elif _is_torch_tensor(b):
                    b.copy_(_numpy_to_template_buffer(acc, b))
                elif _is_cupy_array(b):
                    b[...] = _numpy_to_template_buffer(acc, b)
                else:
                    b[...] = acc
        return res

    def stats(self) -> dict[str, object]:
        return {
            "backend": self.backend_name,
            "num_ranks": self._num_ranks,
            "rank": 0,
            "neighbor_exchanges": self.neighbor_exchanges,
            "alltoall_calls": self.alltoall_calls,
            "allreduce_calls": self.allreduce_calls,
            "allgather_calls": self.allgather_calls,
            "bytes_transferred": self.bytes_transferred,
            "device_transfers": self.device_transfers,
            "zero_copy_transfers": self.zero_copy_transfers,
        }


_NCCL_BACKEND_ALIASES: dict[str, Literal["torch_nccl", "torch_gloo", "cupy_nccl"]] = {
    "torch_nccl": "torch_nccl",
    "nccl": "torch_nccl",
    "torch_gloo": "torch_gloo",
    "gloo": "torch_gloo",
    "cupy_nccl": "cupy_nccl",
    "cupy": "cupy_nccl",
}


class NCCLCommunicator(CommunicatorBackend):
    """Production multi-GPU NCCL / Gloo transport backend (PyTorch-dist & CuPy-NCCL).

    Supports zero-copy GPU-direct collectives directly on NVIDIA Warp CUDA arrays
    (via ``wp.to_torch`` / DLPack / ``__cuda_array_interface__``), PyTorch CUDA
    tensors, CuPy device arrays, and host NumPy arrays:

    * ``torch_nccl`` (multi-GPU Linux nodes, e.g. GCP 4x/8x H100):
      - ``send_recv_neighbors_device`` -> ``torch.distributed.batch_isend_irecv``
      - ``exchange_particles_device`` -> two-phase ``all_to_all_single`` (int64 counts + packed SoA)
      - ``allreduce_sum_device`` -> ``torch.distributed.all_reduce(..., ReduceOp.SUM)``
      - ``allreduce_max_device`` -> ``torch.distributed.all_reduce(..., ReduceOp.MAX)``
      - ``allgather_scalars`` -> ``torch.distributed.all_gather``
    * ``torch_gloo`` (multi-process CPU / Windows / single-GPU CI verification):
      - Same ``torch.distributed`` collectives over the Gloo transport with automatic
        deadlock-free fallback for point-to-point and variable-split all-to-all.
    * ``cupy_nccl`` (direct CuPy NCCL bindings on CUDA streams):
      - ``send_recv_neighbors_device`` -> ``nccl.groupStart(); comm.send/recv(); nccl.groupEnd()``
      - ``exchange_particles_device`` -> grouped NCCL point-to-point count + packed payload exchange
      - ``allreduce_sum_device`` / ``allreduce_max_device`` -> ``comm.allReduce(..., NCCL_SUM/NCCL_MAX)``
      - ``allgather_scalars`` -> ``comm.allGather(...)``

    Fails closed with :class:`~cft_revival.pic2d.models.PIC2DDeviceError` if any
    collective is invoked without an active distributed process group or CuPy NCCL
    communicator.
    """

    def __init__(
        self,
        num_ranks: int,
        *,
        backend: Literal["torch_nccl", "torch_gloo", "cupy_nccl", "nccl", "gloo"] = "torch_nccl",
        rank: int = 0,
        device_id: int = 0,
        process_group: Any = None,
        cupy_comm: Any = None,
        stream: Any = None,
        _torch_mod: Any = None,
        _dist_mod: Any = None,
        _cupy_mod: Any = None,
        _nccl_mod: Any = None,
    ) -> None:
        p = _integer("num_ranks", num_ranks, 1)
        if backend not in _NCCL_BACKEND_ALIASES:
            raise PIC2DValidationError(
                "backend must be 'torch_nccl', 'torch_gloo', 'cupy_nccl', 'nccl', or 'gloo'"
            )
        resolved_backend = _NCCL_BACKEND_ALIASES[backend]
        r = _integer("rank", rank, 0)
        if r >= p:
            raise PIC2DValidationError(f"rank ({r}) must be < num_ranks ({p})")
        dev = _integer("device_id", device_id, 0)
        self._num_ranks = p
        self._backend: Literal["torch_nccl", "torch_gloo", "cupy_nccl"] = resolved_backend
        self._rank = r
        self.device_id = dev
        self._process_group = process_group
        self._cupy_comm = cupy_comm
        self._stream = stream
        self._torch_mod = _torch_mod
        self._dist_mod = _dist_mod
        self._cupy_mod = _cupy_mod
        self._nccl_mod = _nccl_mod

        # Telemetry counters
        self.neighbor_exchanges: int = 0
        self.alltoall_calls: int = 0
        self.allreduce_calls: int = 0
        self.allgather_calls: int = 0
        self.bytes_transferred: int = 0
        self.device_transfers: int = 0
        self.zero_copy_transfers: int = 0

    @property
    def num_ranks(self) -> int:
        return self._num_ranks

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def backend_name(self) -> str:
        return self._backend

    @property
    def is_spmd(self) -> bool:
        return True

    def _get_torch_dist(self) -> tuple[Any, Any]:
        if self._torch_mod is not None and self._dist_mod is not None:
            return self._torch_mod, self._dist_mod
        if find_spec("torch") is None:
            self._fail_uninitialized("torch.distributed")
        import torch  # type: ignore[import-not-found]
        import torch.distributed as dist  # type: ignore[import-not-found]

        return torch, dist

    def _get_cupy_nccl(self) -> tuple[Any, Any]:
        if self._cupy_mod is not None and self._nccl_mod is not None:
            return self._cupy_mod, self._nccl_mod
        if find_spec("cupy") is None:
            self._fail_uninitialized("cupy.cuda.nccl")
        import cupy as cp  # type: ignore[import-not-found]
        import cupy.cuda.nccl as nccl  # type: ignore[import-not-found]

        return cp, nccl

    def _torch_device(self, torch_mod: Any) -> Any:
        if self._backend == "torch_nccl":
            return torch_mod.device(f"cuda:{self.device_id}")
        return torch_mod.device("cpu")

    def _stream_ptr(self, cp_mod: Any) -> int:
        if self._stream is not None:
            return int(getattr(self._stream, "ptr", self._stream))
        return int(cp_mod.cuda.get_current_stream().ptr)

    def is_available(self) -> bool:
        """Return ``True`` only when the selected transport backend is installed and initialized."""

        if self._backend == "torch_nccl":
            if self._torch_mod is not None and self._dist_mod is not None:
                return bool(
                    self._dist_mod.is_initialized() or self._process_group is not None
                )
            if find_spec("torch") is None:
                return False
            try:
                import torch  # type: ignore[import-not-found]
                import torch.distributed as dist  # type: ignore[import-not-found]

                return bool(
                    torch.cuda.is_available()
                    and dist.is_available()
                    and dist.is_nccl_available()
                    and (dist.is_initialized() or self._process_group is not None)
                )
            except Exception:  # pragma: no cover - defensive runtime guard
                return False
        if self._backend == "torch_gloo":
            if self._torch_mod is not None and self._dist_mod is not None:
                return bool(
                    self._dist_mod.is_initialized() or self._process_group is not None
                )
            if find_spec("torch") is None:
                return False
            try:
                import torch.distributed as dist  # type: ignore[import-not-found]

                return bool(
                    dist.is_available()
                    and dist.is_gloo_available()
                    and (dist.is_initialized() or self._process_group is not None)
                )
            except Exception:  # pragma: no cover - defensive runtime guard
                return False
        # cupy_nccl
        if self._cupy_comm is not None and self._cupy_mod is not None and self._nccl_mod is not None:
            return True
        if find_spec("cupy") is None:
            return False
        try:
            import cupy.cuda.nccl as nccl  # type: ignore[import-not-found]

            return bool(nccl.available and self._cupy_comm is not None)
        except Exception:  # pragma: no cover - defensive runtime guard
            return False

    def capabilities(self) -> dict[str, object]:
        """Return structured runtime and collective mapping metadata."""

        if self._backend in ("torch_nccl", "torch_gloo"):
            ops = {
                "neighbor_exchange": "torch.distributed.batch_isend_irecv",
                "particle_migration": "torch.distributed.all_to_all_single",
                "allreduce_sum": "torch.distributed.all_reduce(ReduceOp.SUM)",
                "allreduce_max": "torch.distributed.all_reduce(ReduceOp.MAX)",
                "allgather_scalars": "torch.distributed.all_gather",
            }
        else:
            ops = {
                "neighbor_exchange": "cupy.cuda.nccl.groupStart/send/recv/groupEnd",
                "particle_migration": "cupy.cuda.nccl grouped send/recv",
                "allreduce_sum": "cupy.cuda.nccl.NcclCommunicator.allReduce(NCCL_SUM)",
                "allreduce_max": "cupy.cuda.nccl.NcclCommunicator.allReduce(NCCL_MAX)",
                "allgather_scalars": "cupy.cuda.nccl.NcclCommunicator.allGather",
            }
        return {
            "backend": self._backend,
            "available": self.is_available(),
            "rank": self._rank,
            "world_size": self._num_ranks,
            "device_id": self.device_id,
            "spmd": True,
            "zero_copy_protocols": ["warp_to_torch", "dlpack", "cuda_array_interface"],
            "collectives": ops,
        }

    def _fail_uninitialized(self, op_name: str) -> None:
        raise PIC2DDeviceError(
            f"NCCLCommunicator({self._backend}) cannot execute '{op_name}': "
            "no live multi-GPU/distributed process group is initialized on this host. "
            "Initialize torch.distributed (nccl/gloo), pass a CuPy NcclCommunicator, "
            "or use create_communicator('auto') / LocalInMemoryCommunicator for local runs."
        )

    def _require_ready(self, op_name: str) -> None:
        if not self.is_available():
            self._fail_uninitialized(op_name)

    def barrier(self) -> None:
        self._require_ready("barrier")
        if self._backend in ("torch_nccl", "torch_gloo"):
            _, dist = self._get_torch_dist()
            dist.barrier(group=self._process_group)
        else:
            cp_mod, _ = self._get_cupy_nccl()
            cp_mod.cuda.get_current_stream().synchronize()

    # -- Device-first GPUDirect / NCCL / Gloo primitives --------------------

    def _torch_p2p_neighbors(
        self,
        torch_mod: Any,
        dist: Any,
        send_left_t: Any | None,
        send_right_t: Any | None,
        recv_left_t: Any | None,
        recv_right_t: Any | None,
    ) -> None:
        r = self._rank
        p = self._num_ranks
        group = self._process_group

        if hasattr(dist, "batch_isend_irecv") and hasattr(dist, "P2POp"):
            ops = []
            if r > 0 and send_left_t is not None:
                ops.append(dist.P2POp(dist.isend, send_left_t, r - 1, group=group))
            if r > 0 and recv_left_t is not None:
                ops.append(dist.P2POp(dist.irecv, recv_left_t, r - 1, group=group))
            if r < p - 1 and send_right_t is not None:
                ops.append(dist.P2POp(dist.isend, send_right_t, r + 1, group=group))
            if r < p - 1 and recv_right_t is not None:
                ops.append(dist.P2POp(dist.irecv, recv_right_t, r + 1, group=group))
            if not ops:
                return
            try:
                reqs = dist.batch_isend_irecv(ops)
                for req in reqs:
                    req.wait()
                return
            except (NotImplementedError, RuntimeError):
                if self._backend == "torch_nccl":
                    raise

        # Deadlock-free odd-even fallback (primarily for older Gloo builds)
        is_even = (r % 2) == 0
        # Phase 1: exchange across (even -> odd) and (odd -> even) pairs on right/left
        if is_even:
            if r < p - 1 and send_right_t is not None:
                dist.send(send_right_t, dst=r + 1, group=group)
            if r < p - 1 and recv_right_t is not None:
                dist.recv(recv_right_t, src=r + 1, group=group)
        else:
            if r > 0 and recv_left_t is not None:
                dist.recv(recv_left_t, src=r - 1, group=group)
            if r > 0 and send_left_t is not None:
                dist.send(send_left_t, dst=r - 1, group=group)
        # Phase 2: exchange across (odd -> even) and (even -> odd) pairs
        if not is_even:
            if r < p - 1 and send_right_t is not None:
                dist.send(send_right_t, dst=r + 1, group=group)
            if r < p - 1 and recv_right_t is not None:
                dist.recv(recv_right_t, src=r + 1, group=group)
        else:
            if r > 0 and recv_left_t is not None:
                dist.recv(recv_left_t, src=r - 1, group=group)
            if r > 0 and send_left_t is not None:
                dist.send(send_left_t, dst=r - 1, group=group)

    def send_recv_neighbors_device(
        self,
        send_left: Any,
        send_right: Any,
        *,
        recv_left_shape: tuple[int, ...] | None = None,
        recv_right_shape: tuple[int, ...] | None = None,
        dtype: np.dtype[Any] | type | None = None,
    ) -> tuple[Any, Any]:
        self._require_ready("send_recv_neighbors_device")
        r = self._rank
        p = self._num_ranks
        if p == 1:
            self.neighbor_exchanges += 1
            return None, None

        template = send_left if send_left is not None else send_right
        if dtype is None:
            np_dtype = _buffer_numpy_dtype(template) if template is not None else np.dtype(np.float64)
        else:
            np_dtype = np.dtype(dtype)

        if self._backend in ("torch_nccl", "torch_gloo"):
            torch_mod, dist = self._get_torch_dist()
            dev = self._torch_device(torch_mod)
            t_dtype = _numpy_dtype_to_torch(np_dtype, torch_mod)

            send_left_t = None
            send_right_t = None
            if r > 0 and send_left is not None:
                send_left_t, zc = _buffer_to_torch_zero_copy(send_left, torch_mod=torch_mod, target_device=dev)
                self.bytes_transferred += _buffer_nbytes(send_left_t)
                self.device_transfers += 1
                self.zero_copy_transfers += int(zc)
            if r < p - 1 and send_right is not None:
                send_right_t, zc = _buffer_to_torch_zero_copy(send_right, torch_mod=torch_mod, target_device=dev)
                self.bytes_transferred += _buffer_nbytes(send_right_t)
                self.device_transfers += 1
                self.zero_copy_transfers += int(zc)

            # Exchange receive shapes if not supplied by caller
            if r > 0 and recv_left_shape is None:
                if send_left_t is not None:
                    recv_left_shape = tuple(int(s) for s in send_left_t.shape)
            if r < p - 1 and recv_right_shape is None:
                if send_right_t is not None:
                    recv_right_shape = tuple(int(s) for s in send_right_t.shape)

            recv_left_t = (
                torch_mod.empty(recv_left_shape, dtype=t_dtype, device=dev)
                if (r > 0 and recv_left_shape is not None)
                else None
            )
            recv_right_t = (
                torch_mod.empty(recv_right_shape, dtype=t_dtype, device=dev)
                if (r < p - 1 and recv_right_shape is not None)
                else None
            )

            self._torch_p2p_neighbors(torch_mod, dist, send_left_t, send_right_t, recv_left_t, recv_right_t)
            self.neighbor_exchanges += 1

            out_left = (
                None
                if recv_left_t is None
                else (_torch_to_template_buffer(recv_left_t, template) if template is not None else recv_left_t)
            )
            out_right = (
                None
                if recv_right_t is None
                else (_torch_to_template_buffer(recv_right_t, template) if template is not None else recv_right_t)
            )
            return out_left, out_right

        # cupy_nccl path
        cp_mod, nccl_mod = self._get_cupy_nccl()
        stream_ptr = self._stream_ptr(cp_mod)
        nccl_dt = _numpy_dtype_to_nccl(np_dtype, nccl_mod)

        send_left_cp = None
        send_right_cp = None
        if r > 0 and send_left is not None:
            send_left_cp, zc = _buffer_to_cupy_zero_copy(send_left, cp_mod=cp_mod)
            self.bytes_transferred += int(send_left_cp.nbytes)
            self.device_transfers += 1
            self.zero_copy_transfers += int(zc)
        if r < p - 1 and send_right is not None:
            send_right_cp, zc = _buffer_to_cupy_zero_copy(send_right, cp_mod=cp_mod)
            self.bytes_transferred += int(send_right_cp.nbytes)
            self.device_transfers += 1
            self.zero_copy_transfers += int(zc)

        if r > 0 and recv_left_shape is None and send_left_cp is not None:
            recv_left_shape = tuple(int(s) for s in send_left_cp.shape)
        if r < p - 1 and recv_right_shape is None and send_right_cp is not None:
            recv_right_shape = tuple(int(s) for s in send_right_cp.shape)

        recv_left_cp = (
            cp_mod.empty(recv_left_shape, dtype=np_dtype)
            if (r > 0 and recv_left_shape is not None)
            else None
        )
        recv_right_cp = (
            cp_mod.empty(recv_right_shape, dtype=np_dtype)
            if (r < p - 1 and recv_right_shape is not None)
            else None
        )

        nccl_mod.groupStart()
        try:
            if r > 0 and send_left_cp is not None:
                self._cupy_comm.send(send_left_cp.data.ptr, send_left_cp.size, nccl_dt, r - 1, stream_ptr)
            if r > 0 and recv_left_cp is not None:
                self._cupy_comm.recv(recv_left_cp.data.ptr, recv_left_cp.size, nccl_dt, r - 1, stream_ptr)
            if r < p - 1 and send_right_cp is not None:
                self._cupy_comm.send(send_right_cp.data.ptr, send_right_cp.size, nccl_dt, r + 1, stream_ptr)
            if r < p - 1 and recv_right_cp is not None:
                self._cupy_comm.recv(recv_right_cp.data.ptr, recv_right_cp.size, nccl_dt, r + 1, stream_ptr)
        finally:
            nccl_mod.groupEnd()
        self.neighbor_exchanges += 1

        out_left = (
            None
            if recv_left_cp is None
            else (_cupy_to_template_buffer(recv_left_cp, template) if template is not None else recv_left_cp)
        )
        out_right = (
            None
            if recv_right_cp is None
            else (_cupy_to_template_buffer(recv_right_cp, template) if template is not None else recv_right_cp)
        )
        return out_left, out_right

    def exchange_field_halos_device(
        self,
        local_fields: Any,
        slabs: Sequence["SubdomainSlab"],
        *,
        in_place: bool = False,
    ) -> Any:
        self._require_ready("exchange_field_halos_device")
        r = self._rank
        p = self._num_ranks
        buf = local_fields if _is_single_buffer(local_fields) else local_fields[r]
        out = buf if in_place else _copy_device_buffer(buf)
        if p == 1:
            return out

        s = slabs[r]
        shape = _buffer_shape(out)
        nr_nodes = shape[0]
        trailing = shape[2:]
        np_dtype = _buffer_numpy_dtype(out)
        can_start_loc = s.left_halo
        can_end_loc = can_start_loc + s.canonical_node_count

        send_left = None
        recv_left_shape = None
        if r > 0:
            width_for_left = 1 + slabs[r - 1].right_halo
            send_left = _extract_axial_slice_device(out, can_start_loc, can_start_loc + width_for_left)
            if s.left_halo > 0:
                recv_left_shape = (nr_nodes, s.left_halo, *trailing)

        send_right = None
        recv_right_shape = None
        if r < p - 1:
            width_for_right = slabs[r + 1].left_halo
            send_right = _extract_axial_slice_device(out, can_end_loc - width_for_right, can_end_loc)
            right_width = shape[1] - can_end_loc
            if right_width > 0:
                recv_right_shape = (nr_nodes, right_width, *trailing)

        recv_left, recv_right = self.send_recv_neighbors_device(
            send_left,
            send_right,
            recv_left_shape=recv_left_shape,
            recv_right_shape=recv_right_shape,
            dtype=np_dtype,
        )
        if r > 0 and recv_left is not None:
            _write_axial_slice_device(out, 0, s.left_halo, recv_left)
        if r < p - 1 and recv_right is not None:
            _write_axial_slice_device(out, can_end_loc, shape[1], recv_right)
        return out

    def _torch_all_to_all_variable(
        self,
        torch_mod: Any,
        dist: Any,
        send_tensor: Any,
        recv_tensor: Any,
        send_splits: list[int],
        recv_splits: list[int],
    ) -> None:
        group = self._process_group
        try:
            dist.all_to_all_single(
                recv_tensor,
                send_tensor,
                output_split_sizes=recv_splits,
                input_split_sizes=send_splits,
                group=group,
            )
            return
        except (NotImplementedError, RuntimeError):
            if self._backend == "torch_nccl":
                raise
        # List-based fallback for Gloo builds without variable-split all_to_all_single
        in_list = list(torch_mod.split(send_tensor, send_splits, dim=0))
        out_list = list(torch_mod.split(recv_tensor, recv_splits, dim=0))
        try:
            dist.all_to_all(out_list, in_list, group=group)
            if recv_tensor.shape[0] > 0:
                recv_tensor.copy_(torch_mod.cat(out_list, dim=0))
            return
        except (NotImplementedError, RuntimeError):
            pass
        # Final P2P fallback on Gloo using rank-ordered pair schedule (deadlock-free)
        r = self._rank
        p = self._num_ranks
        if send_splits[r] > 0 and recv_splits[r] > 0:
            out_list[r].copy_(in_list[r])
        for i in range(p):
            for j in range(i + 1, p):
                if r == i:
                    if send_splits[j] > 0:
                        dist.send(in_list[j].contiguous(), dst=j, group=group)
                    if recv_splits[j] > 0:
                        dist.recv(out_list[j], src=j, group=group)
                elif r == j:
                    if recv_splits[i] > 0:
                        dist.recv(out_list[i], src=i, group=group)
                    if send_splits[i] > 0:
                        dist.send(in_list[i].contiguous(), dst=i, group=group)
        if recv_tensor.shape[0] > 0:
            recv_tensor.copy_(torch_mod.cat(out_list, dim=0))

    def exchange_particles_device(
        self,
        outbound: Any,
        *,
        field_dtypes: Mapping[str, np.dtype[Any] | type] | None = None,
    ) -> Any:
        """Two-phase variable-length particle exchange (int64 counts + packed SoA tensors)."""

        self._require_ready("exchange_particles_device")
        p = self._num_ranks
        r = self._rank
        my_outbound: Mapping[int, Mapping[str, Any]] = (
            outbound if isinstance(outbound, Mapping) else outbound[r]
        )

        # Find a template buffer (if any) to preserve container type on return
        template_buf: Any = None
        local_schema: dict[str, str] = {}
        if field_dtypes is not None:
            for k, dt in field_dtypes.items():
                local_schema[str(k)] = np.dtype(dt).str
        for dst_fields in my_outbound.values():
            for k, arr in dst_fields.items():
                if template_buf is None:
                    template_buf = arr
                local_schema.setdefault(str(k), _buffer_numpy_dtype(arr).str)

        send_counts_list = [0] * p
        for dst, fields in my_outbound.items():
            if not (0 <= dst < p):
                raise PIC2DValidationError(f"invalid destination rank {dst} for num_ranks={p}")
            if fields:
                first_arr = next(iter(fields.values()))
                send_counts_list[dst] = _buffer_shape(first_arr)[0]

        if self._backend in ("torch_nccl", "torch_gloo"):
            torch_mod, dist = self._get_torch_dist()
            dev = self._torch_device(torch_mod)
            group = self._process_group

            # Harmonize field schema across ranks when field_dtypes was not explicitly passed
            if field_dtypes is None and hasattr(dist, "all_gather_object"):
                gathered_schemas: list[dict[str, str]] = [{} for _ in range(p)]
                dist.all_gather_object(gathered_schemas, local_schema, group=group)
                merged_schema: dict[str, str] = {}
                for sch in gathered_schemas:
                    merged_schema.update(sch)
            else:
                merged_schema = dict(local_schema)

            # Phase 1: Exchange exact int64 particle counts per destination rank
            send_counts_t = torch_mod.tensor(send_counts_list, dtype=torch_mod.int64, device=dev)
            recv_counts_t = torch_mod.empty(p, dtype=torch_mod.int64, device=dev)
            self._torch_all_to_all_variable(torch_mod, dist, send_counts_t, recv_counts_t, [1] * p, [1] * p)
            recv_counts_list = [int(x) for x in recv_counts_t.detach().cpu().tolist()]
            self.bytes_transferred += _buffer_nbytes(send_counts_t)

            total_send = sum(send_counts_list)
            total_recv = sum(recv_counts_list)
            inbound: dict[int, dict[str, Any]] = {}

            if not merged_schema or (total_send == 0 and total_recv == 0):
                self.alltoall_calls += 1
                return inbound

            # Group fields by numpy dtype so each dtype transfers in ONE packed all_to_all_single
            dtype_groups: dict[str, list[str]] = {}
            for key in sorted(merged_schema.keys()):
                dtype_groups.setdefault(merged_schema[key], []).append(key)

            for dtype_str, keys in sorted(dtype_groups.items()):
                np_dt = np.dtype(dtype_str)
                t_dt = _numpy_dtype_to_torch(np_dt, torch_mod)
                n_cols = len(keys)
                send_packed = torch_mod.empty((total_send, n_cols), dtype=t_dt, device=dev)
                offset = 0
                for dst in range(p):
                    cnt = send_counts_list[dst]
                    if cnt == 0:
                        continue
                    fields = my_outbound[dst]
                    for col, key in enumerate(keys):
                        t_col, zc = _buffer_to_torch_zero_copy(fields[key], torch_mod=torch_mod, target_device=dev)
                        send_packed[offset : offset + cnt, col].copy_(t_col.to(dtype=t_dt))
                        self.zero_copy_transfers += int(zc)
                    offset += cnt

                recv_packed = torch_mod.empty((total_recv, n_cols), dtype=t_dt, device=dev)
                self._torch_all_to_all_variable(
                    torch_mod,
                    dist,
                    send_packed,
                    recv_packed,
                    send_counts_list,
                    recv_counts_list,
                )
                self.bytes_transferred += _buffer_nbytes(send_packed)
                self.device_transfers += 1

                # Unpack by source rank
                r_off = 0
                for src in range(p):
                    cnt = recv_counts_list[src]
                    if cnt == 0:
                        continue
                    src_pkt = inbound.setdefault(src, {})
                    for col, key in enumerate(keys):
                        col_t = recv_packed[r_off : r_off + cnt, col].contiguous()
                        src_pkt[key] = (
                            _torch_to_template_buffer(col_t, template_buf)
                            if template_buf is not None
                            else np.ascontiguousarray(col_t.detach().cpu().numpy())
                        )
                    r_off += cnt

            self.alltoall_calls += 1
            return inbound

        # cupy_nccl two-phase grouped point-to-point exchange
        cp_mod, nccl_mod = self._get_cupy_nccl()
        stream_ptr = self._stream_ptr(cp_mod)

        send_counts_cp = cp_mod.asarray(np.asarray(send_counts_list, dtype=np.int64))
        recv_counts_cp = cp_mod.empty(p, dtype=np.int64)
        nccl_mod.groupStart()
        try:
            for peer in range(p):
                if peer == r:
                    recv_counts_cp[peer] = send_counts_cp[peer]
                    continue
                self._cupy_comm.send(
                    send_counts_cp[peer : peer + 1].data.ptr, 1, nccl_mod.NCCL_INT64, peer, stream_ptr
                )
                self._cupy_comm.recv(
                    recv_counts_cp[peer : peer + 1].data.ptr, 1, nccl_mod.NCCL_INT64, peer, stream_ptr
                )
        finally:
            nccl_mod.groupEnd()
        recv_counts_list = [int(x) for x in recv_counts_cp.get().tolist()]
        self.bytes_transferred += int(send_counts_cp.nbytes)

        inbound_cp: dict[int, dict[str, Any]] = {}
        if not local_schema or (sum(send_counts_list) == 0 and sum(recv_counts_list) == 0):
            self.alltoall_calls += 1
            return inbound_cp

        dtype_groups_cp: dict[str, list[str]] = {}
        for key in sorted(local_schema.keys()):
            dtype_groups_cp.setdefault(local_schema[key], []).append(key)

        for dtype_str, keys in sorted(dtype_groups_cp.items()):
            np_dt = np.dtype(dtype_str)
            nccl_dt = _numpy_dtype_to_nccl(np_dt, nccl_mod)
            n_cols = len(keys)
            send_bufs: dict[int, Any] = {}
            recv_bufs: dict[int, Any] = {}

            for peer in range(p):
                sc = send_counts_list[peer]
                if sc > 0:
                    packed = cp_mod.empty((sc, n_cols), dtype=np_dt)
                    fields = my_outbound[peer]
                    for col, key in enumerate(keys):
                        arr_cp, zc = _buffer_to_cupy_zero_copy(fields[key], cp_mod=cp_mod)
                        packed[:, col] = arr_cp.astype(np_dt, copy=False)
                        self.zero_copy_transfers += int(zc)
                    send_bufs[peer] = packed
                rc = recv_counts_list[peer]
                if rc > 0:
                    recv_bufs[peer] = cp_mod.empty((rc, n_cols), dtype=np_dt)

            if r in send_bufs and r in recv_bufs:
                recv_bufs[r][...] = send_bufs[r]

            nccl_mod.groupStart()
            try:
                for peer in range(p):
                    if peer == r:
                        continue
                    if peer in send_bufs:
                        sb = send_bufs[peer]
                        self._cupy_comm.send(sb.data.ptr, sb.size, nccl_dt, peer, stream_ptr)
                        self.bytes_transferred += int(sb.nbytes)
                    if peer in recv_bufs:
                        rb = recv_bufs[peer]
                        self._cupy_comm.recv(rb.data.ptr, rb.size, nccl_dt, peer, stream_ptr)
            finally:
                nccl_mod.groupEnd()
            self.device_transfers += 1

            for src, rb in recv_bufs.items():
                src_pkt = inbound_cp.setdefault(src, {})
                for col, key in enumerate(keys):
                    col_cp = cp_mod.ascontiguousarray(rb[:, col])
                    src_pkt[key] = (
                        _cupy_to_template_buffer(col_cp, template_buf)
                        if template_buf is not None
                        else np.ascontiguousarray(col_cp.get())
                    )

        self.alltoall_calls += 1
        return inbound_cp

    def _allreduce_device_impl(self, buffers: Any, *, op: Literal["sum", "max"], in_place: bool) -> Any:
        self._require_ready(f"allreduce_{op}_device")
        buf = buffers if _is_single_buffer(buffers) else buffers[self._rank]
        if self._num_ranks == 1:
            self.allreduce_calls += 1
            self.bytes_transferred += _buffer_nbytes(buf)
            return buf if in_place else _copy_device_buffer(buf)

        if self._backend in ("torch_nccl", "torch_gloo"):
            torch_mod, dist = self._get_torch_dist()
            dev = self._torch_device(torch_mod)
            t, zc = _buffer_to_torch_zero_copy(buf, torch_mod=torch_mod, target_device=dev)
            work = t if (in_place and zc) else t.clone()
            reduce_op = dist.ReduceOp.SUM if op == "sum" else dist.ReduceOp.MAX
            dist.all_reduce(work, op=reduce_op, group=self._process_group)
            self.allreduce_calls += 1
            self.bytes_transferred += _buffer_nbytes(work)
            self.device_transfers += 1
            self.zero_copy_transfers += int(zc)
            if in_place and not zc:
                out_buf = _torch_to_template_buffer(work, buf)
                if _is_warp_array(buf):
                    import warp as wp  # type: ignore[import-not-found]

                    wp.copy(buf, out_buf)
                elif _is_torch_tensor(buf):
                    buf.copy_(work.to(device=buf.device, dtype=buf.dtype))
                elif isinstance(buf, np.ndarray):
                    buf[...] = work.detach().cpu().numpy()
                return buf
            return buf if (in_place and zc) else _torch_to_template_buffer(work, buf)

        # cupy_nccl path
        cp_mod, nccl_mod = self._get_cupy_nccl()
        stream_ptr = self._stream_ptr(cp_mod)
        src_cp, zc = _buffer_to_cupy_zero_copy(buf, cp_mod=cp_mod)
        dst_cp = src_cp if (in_place and zc) else cp_mod.empty_like(src_cp)
        nccl_dt = _numpy_dtype_to_nccl(src_cp.dtype, nccl_mod)
        nccl_op = nccl_mod.NCCL_SUM if op == "sum" else nccl_mod.NCCL_MAX
        self._cupy_comm.allReduce(
            src_cp.data.ptr, dst_cp.data.ptr, src_cp.size, nccl_dt, nccl_op, stream_ptr
        )
        self.allreduce_calls += 1
        self.bytes_transferred += int(src_cp.nbytes)
        self.device_transfers += 1
        self.zero_copy_transfers += int(zc)
        if in_place and not zc:
            out_buf = _cupy_to_template_buffer(dst_cp, buf)
            if isinstance(buf, np.ndarray):
                buf[...] = dst_cp.get()
            elif _is_warp_array(buf):
                import warp as wp  # type: ignore[import-not-found]

                wp.copy(buf, out_buf)
            return buf
        return buf if (in_place and zc) else _cupy_to_template_buffer(dst_cp, buf)

    def allreduce_sum_device(self, buffers: Any, *, in_place: bool = False) -> Any:
        return self._allreduce_device_impl(buffers, op="sum", in_place=in_place)

    def allreduce_max_device(self, buffers: Any, *, in_place: bool = False) -> Any:
        return self._allreduce_device_impl(buffers, op="max", in_place=in_place)

    # -- Host-compatible CommunicatorBackend contract -----------------------

    def send_recv_neighbors(
        self,
        send_to_left: Sequence[np.ndarray | None],
        send_to_right: Sequence[np.ndarray | None],
    ) -> tuple[list[np.ndarray | None], list[np.ndarray | None]]:
        self._require_ready("send_recv_neighbors")
        p = self._num_ranks
        r = self._rank
        if len(send_to_left) != p or len(send_to_right) != p:
            raise PIC2DValidationError(f"neighbor send lists must have length {p}")
        recv_l, recv_r = self.send_recv_neighbors_device(send_to_left[r], send_to_right[r])
        out_left: list[np.ndarray | None] = [None] * p
        out_right: list[np.ndarray | None] = [None] * p
        out_left[r] = None if recv_l is None else _buffer_to_numpy(recv_l)
        out_right[r] = None if recv_r is None else _buffer_to_numpy(recv_r)
        return out_left, out_right

    def alltoall_particles(
        self,
        outbound: Sequence[Mapping[int, Mapping[str, np.ndarray]]],
    ) -> list[dict[int, dict[str, np.ndarray]]]:
        self._require_ready("alltoall_particles")
        p = self._num_ranks
        r = self._rank
        if len(outbound) != p:
            raise PIC2DValidationError(f"outbound particle payloads must have length {p}")
        my_in = self.exchange_particles_device(outbound[r])
        inbound: list[dict[int, dict[str, np.ndarray]]] = [{} for _ in range(p)]
        inbound[r] = {src: {k: _buffer_to_numpy(v) for k, v in pkt.items()} for src, pkt in my_in.items()}
        return inbound

    def allreduce_sum(self, arrays: Sequence[np.ndarray] | np.ndarray) -> np.ndarray:
        self._require_ready("allreduce_sum")
        local_arr = np.ascontiguousarray(arrays if isinstance(arrays, np.ndarray) else arrays[self._rank])
        return _buffer_to_numpy(self.allreduce_sum_device(local_arr))

    def allreduce_max(self, arrays: Sequence[np.ndarray] | np.ndarray) -> np.ndarray:
        self._require_ready("allreduce_max")
        local_arr = np.ascontiguousarray(arrays if isinstance(arrays, np.ndarray) else arrays[self._rank])
        return _buffer_to_numpy(self.allreduce_max_device(local_arr))

    def allgather_scalars(self, values: Sequence[float] | np.ndarray | float) -> np.ndarray:
        self._require_ready("allgather_scalars")
        if isinstance(values, Real):
            local_val = float(values)
        else:
            arr = np.asarray(values, dtype=np.float64).ravel()
            local_val = float(arr[0] if arr.size == 1 else arr[self._rank])

        p = self._num_ranks
        if self._backend in ("torch_nccl", "torch_gloo"):
            torch_mod, dist = self._get_torch_dist()
            dev = self._torch_device(torch_mod)
            send_t = torch_mod.tensor([local_val], dtype=torch_mod.float64, device=dev)
            recv_list = [torch_mod.empty(1, dtype=torch_mod.float64, device=dev) for _ in range(p)]
            dist.all_gather(recv_list, send_t, group=self._process_group)
            out = np.array([float(t.item()) for t in recv_list], dtype=np.float64)
            self.allgather_calls += 1
            self.bytes_transferred += 8 * p
            return out

        cp_mod, nccl_mod = self._get_cupy_nccl()
        stream_ptr = self._stream_ptr(cp_mod)
        send_cp = cp_mod.asarray(np.array([local_val], dtype=np.float64))
        recv_cp = cp_mod.empty(p, dtype=np.float64)
        self._cupy_comm.allGather(send_cp.data.ptr, recv_cp.data.ptr, 1, nccl_mod.NCCL_FLOAT64, stream_ptr)
        self.allgather_calls += 1
        self.bytes_transferred += 8 * p
        return np.ascontiguousarray(recv_cp.get(), dtype=np.float64)

    def stats(self) -> dict[str, object]:
        return {
            "backend": self._backend,
            "num_ranks": self._num_ranks,
            "rank": self._rank,
            "device_id": self.device_id,
            "available": self.is_available(),
            "neighbor_exchanges": self.neighbor_exchanges,
            "alltoall_calls": self.alltoall_calls,
            "allreduce_calls": self.allreduce_calls,
            "allgather_calls": self.allgather_calls,
            "bytes_transferred": self.bytes_transferred,
            "device_transfers": self.device_transfers,
            "zero_copy_transfers": self.zero_copy_transfers,
        }


# Backwards-compatible alias for earlier callers/tests referencing NCCLCommunicatorStub
NCCLCommunicatorStub = NCCLCommunicator


def discover_comm_backends() -> dict[str, object]:
    """Probe available multi-GPU / multi-process communication backends on this host."""

    is_linux = sys.platform.startswith("linux")
    warp_cuda = False
    warp_gpu_count = 0
    if find_spec("warp") is not None:
        try:
            import warp as wp  # type: ignore[import-not-found]

            warp_cuda = bool(wp.is_cuda_available())
            warp_gpu_count = int(wp.get_cuda_device_count()) if warp_cuda else 0
        except Exception:
            warp_cuda = False
            warp_gpu_count = 0

    torch_installed = find_spec("torch") is not None
    torch_cuda = False
    torch_gpu_count = 0
    dist_avail = False
    nccl_avail = False
    gloo_avail = False
    dist_init = False
    dist_backend: str | None = None
    if torch_installed:
        try:
            import torch  # type: ignore[import-not-found]
            import torch.distributed as dist  # type: ignore[import-not-found]

            torch_cuda = bool(torch.cuda.is_available())
            torch_gpu_count = int(torch.cuda.device_count()) if torch_cuda else 0
            dist_avail = bool(dist.is_available())
            nccl_avail = bool(dist_avail and dist.is_nccl_available())
            gloo_avail = bool(dist_avail and dist.is_gloo_available())
            dist_init = bool(dist_avail and dist.is_initialized())
            if dist_init:
                dist_backend = str(dist.get_backend())
        except Exception:
            pass

    cupy_nccl = False
    if find_spec("cupy") is not None:
        try:
            import cupy.cuda.nccl as nccl  # type: ignore[import-not-found]

            cupy_nccl = bool(nccl.available)
        except Exception:
            cupy_nccl = False

    gpu_count = max(torch_gpu_count, warp_gpu_count)
    env_world = int(os.environ.get("WORLD_SIZE", "1"))

    if dist_init and dist_backend == "nccl":
        recommended = "torch_nccl"
    elif dist_init and dist_backend == "gloo":
        recommended = "torch_gloo"
    elif is_linux and torch_cuda and nccl_avail and (gpu_count >= 2 or env_world > 1):
        recommended = "torch_nccl"
    elif is_linux and cupy_nccl and gpu_count >= 2:
        recommended = "cupy_nccl"
    elif dist_avail and gloo_avail and env_world > 1:
        recommended = "torch_gloo"
    else:
        recommended = "local_in_memory"

    return {
        "platform": sys.platform,
        "cuda_device_count": gpu_count,
        "warp_cuda_available": warp_cuda,
        "torch_installed": torch_installed,
        "torch_cuda_available": torch_cuda,
        "torch_distributed_available": dist_avail,
        "torch_nccl_available": nccl_avail,
        "torch_gloo_available": gloo_avail,
        "torch_distributed_initialized": dist_init,
        "torch_distributed_backend": dist_backend,
        "cupy_nccl_available": cupy_nccl,
        "env_world_size": env_world,
        "recommended_backend": recommended,
    }


def create_communicator(
    backend: Literal["auto", "nccl", "gloo", "local", "torch_nccl", "torch_gloo", "cupy_nccl"] = "auto",
    *,
    rank: int | None = None,
    world_size: int | None = None,
    device_id: int | None = None,
    process_group: Any = None,
    cupy_comm: Any = None,
    init_process_group: bool = False,
    init_method: str | None = None,
    timeout_s: float = 300.0,
) -> CommunicatorBackend:
    """Create the appropriate multi-GPU or local communicator backend.

    Selection policy for ``backend="auto"``:

    1. If ``cupy_comm`` is provided, returns ``NCCLCommunicator(..., backend="cupy_nccl")``.
    2. If ``torch.distributed`` is already initialized (or ``process_group`` is given),
       binds to the live ``nccl`` or ``gloo`` process group automatically.
    3. If ``init_process_group=True``, initializes ``nccl`` on multi-GPU Linux nodes
       (e.g. GCP 4x/8x H100) or ``gloo`` for multi-process CPU/Windows execution.
    4. Otherwise gracefully falls back to :class:`LocalInMemoryCommunicator` for
       deterministic in-process verification and single-process runs.
    """

    valid_backends = ("auto", "nccl", "gloo", "local", "torch_nccl", "torch_gloo", "cupy_nccl")
    if backend not in valid_backends:
        raise PIC2DValidationError(
            f"backend must be one of {valid_backends}, got {backend!r}"
        )

    # Infer world_size / rank from explicit args -> active torch.distributed -> env vars -> (1, 0)
    inferred_world: int | None = world_size
    inferred_rank: int | None = rank
    active_dist_backend: str | None = None
    if find_spec("torch") is not None:
        try:
            import torch.distributed as dist  # type: ignore[import-not-found]

            if dist.is_available() and dist.is_initialized():
                active_dist_backend = str(dist.get_backend(process_group))
                if inferred_world is None:
                    inferred_world = int(dist.get_world_size(process_group))
                if inferred_rank is None:
                    inferred_rank = int(dist.get_rank(process_group))
        except Exception:
            pass

    if inferred_world is None:
        inferred_world = int(os.environ.get("WORLD_SIZE", "1"))
    if inferred_rank is None:
        inferred_rank = int(os.environ.get("RANK", "0"))

    ws = _integer("world_size", inferred_world, 1)
    rk = _integer("rank", inferred_rank, 0)
    if rk >= ws:
        raise PIC2DValidationError(f"rank ({rk}) must be < world_size ({ws})")

    if device_id is None:
        env_local_rank = os.environ.get("LOCAL_RANK")
        dev = int(env_local_rank) if env_local_rank is not None else rk
    else:
        dev = _integer("device_id", device_id, 0)

    def _maybe_init_torch_dist(dist_backend_name: Literal["nccl", "gloo"]) -> None:
        if not init_process_group:
            return
        if find_spec("torch") is None:
            raise PIC2DDeviceError(
                f"Cannot initialize torch.distributed ({dist_backend_name}): PyTorch is not installed."
            )
        import torch  # type: ignore[import-not-found]
        import torch.distributed as dist  # type: ignore[import-not-found]

        if not dist.is_available():
            raise PIC2DDeviceError("torch.distributed is not available in this PyTorch build.")
        if dist_backend_name == "nccl" and not (torch.cuda.is_available() and dist.is_nccl_available()):
            raise PIC2DDeviceError("NCCL backend requested but CUDA/NCCL is unavailable on this host.")
        if not dist.is_initialized():
            if dist_backend_name == "nccl" and torch.cuda.is_available():
                torch.cuda.set_device(dev % max(1, torch.cuda.device_count()))
            kwargs: dict[str, Any] = {
                "backend": dist_backend_name,
                "timeout": timedelta(seconds=float(timeout_s)),
            }
            if init_method is not None:
                kwargs["init_method"] = init_method
                kwargs["rank"] = rk
                kwargs["world_size"] = ws
            dist.init_process_group(**kwargs)

    if backend == "local":
        return LocalInMemoryCommunicator(ws)

    if backend in ("nccl", "torch_nccl"):
        _maybe_init_torch_dist("nccl")
        return NCCLCommunicator(
            ws, backend="torch_nccl", rank=rk, device_id=dev, process_group=process_group
        )

    if backend in ("gloo", "torch_gloo"):
        _maybe_init_torch_dist("gloo")
        return NCCLCommunicator(
            ws, backend="torch_gloo", rank=rk, device_id=dev, process_group=process_group
        )

    if backend == "cupy_nccl":
        return NCCLCommunicator(
            ws, backend="cupy_nccl", rank=rk, device_id=dev, cupy_comm=cupy_comm
        )

    # backend == "auto"
    if cupy_comm is not None:
        return NCCLCommunicator(ws, backend="cupy_nccl", rank=rk, device_id=dev, cupy_comm=cupy_comm)

    if active_dist_backend is not None or process_group is not None:
        resolved = "torch_nccl" if active_dist_backend == "nccl" else "torch_gloo"
        return NCCLCommunicator(
            ws, backend=resolved, rank=rk, device_id=dev, process_group=process_group
        )

    if init_process_group:
        info = discover_comm_backends()
        if (
            sys.platform.startswith("linux")
            and bool(info["torch_cuda_available"])
            and bool(info["torch_nccl_available"])
        ):
            _maybe_init_torch_dist("nccl")
            return NCCLCommunicator(
                ws, backend="torch_nccl", rank=rk, device_id=dev, process_group=process_group
            )
        if bool(info["torch_gloo_available"]):
            _maybe_init_torch_dist("gloo")
            return NCCLCommunicator(
                ws, backend="torch_gloo", rank=rk, device_id=dev, process_group=process_group
            )

    return LocalInMemoryCommunicator(ws)


@dataclass(frozen=True, slots=True)
class SubdomainSlab:
    """Geometry and index window for one axial subdomain rank."""

    rank: int
    z_cell_start: int
    z_cell_end: int
    left_halo: int
    right_halo: int
    canonical_node_start: int
    canonical_node_end: int
    local_node_start: int
    local_node_end: int
    z_min_m: float
    z_max_m: float

    @property
    def owned_cells(self) -> int:
        return self.z_cell_end - self.z_cell_start

    @property
    def canonical_node_count(self) -> int:
        return self.canonical_node_end - self.canonical_node_start

    @property
    def local_node_count(self) -> int:
        return self.local_node_end - self.local_node_start

    @property
    def canonical_local_slice(self) -> slice:
        """Local axial slice corresponding to this rank's canonical owned nodes."""

        offset = self.canonical_node_start - self.local_node_start
        return slice(offset, offset + self.canonical_node_count)

    @property
    def global_local_slice(self) -> slice:
        """Global axial node slice covered by this rank's local buffer (including halos)."""

        return slice(self.local_node_start, self.local_node_end)

    @property
    def global_canonical_slice(self) -> slice:
        """Global axial node slice canonically owned by this rank."""

        return slice(self.canonical_node_start, self.canonical_node_end)

    def to_dict(self) -> dict[str, object]:
        return {
            "rank": self.rank,
            "z_cell_start": self.z_cell_start,
            "z_cell_end": self.z_cell_end,
            "owned_cells": self.owned_cells,
            "left_halo": self.left_halo,
            "right_halo": self.right_halo,
            "canonical_node_start": self.canonical_node_start,
            "canonical_node_end": self.canonical_node_end,
            "local_node_start": self.local_node_start,
            "local_node_end": self.local_node_end,
            "z_min_m": self.z_min_m,
            "z_max_m": self.z_max_m,
        }


@dataclass(frozen=True, slots=True)
class MigrationResult:
    """Result of exact cross-rank particle migration."""

    rank_particles: list[ParticleArrays]
    extra_fields: list[dict[str, np.ndarray]] | None
    migrated_count: int
    transfer_matrix: np.ndarray


@dataclass(frozen=True, slots=True)
class DeviceMigrationResult:
    """Result of two-phase device-side particle migration (SPMD or multi-rank)."""

    particles: Any
    extra_fields: Any
    migrated_count: int
    send_counts: np.ndarray
    recv_counts: np.ndarray
    transfer_matrix: np.ndarray | None
    bytes_transferred: int


@dataclass(frozen=True, slots=True)
class RebalanceResult:
    """Result of dynamic load-balanced split update and particle migration."""

    old_splits: tuple[int, ...]
    new_splits: tuple[int, ...]
    counts_before: np.ndarray
    counts_after: np.ndarray
    imbalance_before: float
    imbalance_after: float
    migration: MigrationResult


def load_imbalance(counts: Sequence[int] | np.ndarray) -> float:
    """Relative peak-over-mean load imbalance ``max(N_r) / mean(N_r) - 1``."""

    arr = np.asarray(counts, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise PIC2DValidationError("counts must be a non-empty 1-D sequence")
    if np.any(arr < 0.0) or not np.isfinite(arr).all():
        raise PIC2DValidationError("counts must be finite and non-negative")
    total = float(arr.sum())
    if arr.size == 1 or total == 0.0:
        return 0.0
    mean = total / arr.size
    return float(arr.max() / mean - 1.0)


def _uniform_splits(nz: int, num_ranks: int) -> tuple[int, ...]:
    if num_ranks > nz:
        raise PIC2DValidationError(
            f"num_ranks ({num_ranks}) cannot exceed axial_cells ({nz})"
        )
    base, rem = divmod(nz, num_ranks)
    splits = [0]
    cur = 0
    for r in range(num_ranks):
        cur += base + (1 if r < rem else 0)
        splits.append(cur)
    return tuple(splits)


def _validate_splits(z_splits: Sequence[int], nz: int, num_ranks: int) -> tuple[int, ...]:
    if len(z_splits) != num_ranks + 1:
        raise PIC2DValidationError(
            f"z_splits must have length num_ranks + 1 ({num_ranks + 1}), got {len(z_splits)}"
        )
    parsed = tuple(_integer(f"z_splits[{k}]", v, 0) for k, v in enumerate(z_splits))
    if parsed[0] != 0 or parsed[-1] != nz:
        raise PIC2DValidationError(f"z_splits must start at 0 and end at axial_cells ({nz})")
    for r in range(num_ranks):
        if parsed[r + 1] <= parsed[r]:
            raise PIC2DValidationError("z_splits must be strictly increasing (every rank needs >= 1 cell)")
    return parsed


def _evaluate_splits_cost(cdf: np.ndarray, splits: tuple[int, ...]) -> tuple[float, float]:
    loads = np.array([cdf[splits[r + 1]] - cdf[splits[r]] for r in range(len(splits) - 1)], dtype=np.float64)
    imb = load_imbalance(loads)
    spread = float(loads.max() - loads.min())
    return imb, spread


def _quantile_splits(cdf: np.ndarray, num_ranks: int, min_cells: int) -> tuple[int, ...]:
    nz = int(cdf.shape[0] - 1)
    total = float(cdf[-1])
    splits = [0]
    prev = 0
    for k in range(1, num_ranks):
        lo = prev + min_cells
        hi = nz - (num_ranks - k) * min_cells
        target = total * (k / num_ranks)
        window = cdf[lo : hi + 1]
        best_offset = int(np.argmin(np.abs(window - target)))
        j_k = lo + best_offset
        splits.append(j_k)
        prev = j_k
    splits.append(nz)
    return tuple(splits)


def _minimax_splits(cdf: np.ndarray, num_ranks: int, min_cells: int) -> tuple[int, ...]:
    """Exact binary-search minimax partition minimizing maximum slab work."""

    nz = int(cdf.shape[0] - 1)
    total = float(cdf[-1])
    if total <= 0.0:
        return _uniform_splits(nz, num_ranks)

    def _try_cap(cap: float) -> tuple[int, ...] | None:
        splits = [0]
        prev = 0
        for r in range(num_ranks - 1):
            rem = num_ranks - 1 - r
            lo = prev + min_cells
            hi = nz - rem * min_cells
            if cdf[lo] - cdf[prev] > cap:
                return None
            # Largest j in [lo, hi] with cdf[j] - cdf[prev] <= cap
            limit = cdf[prev] + cap
            idx = int(np.searchsorted(cdf[lo : hi + 1], limit, side="right")) - 1
            j_next = lo + max(0, idx)
            splits.append(j_next)
            prev = j_next
        if cdf[nz] - cdf[prev] > cap:
            return None
        splits.append(nz)
        return tuple(splits)

    lo_cap = total / num_ranks
    hi_cap = total
    best = _try_cap(hi_cap)
    if best is None:  # pragma: no cover - defensive fallback
        return _uniform_splits(nz, num_ranks)
    for _ in range(52):
        mid = 0.5 * (lo_cap + hi_cap)
        cand = _try_cap(mid)
        if cand is not None:
            best = cand
            hi_cap = mid
        else:
            lo_cap = mid
    return best


def compute_balanced_splits(
    cell_weights: np.ndarray,
    num_ranks: int,
    *,
    min_cells: int = 1,
    cell_work_floor: float = 0.0,
) -> tuple[int, ...]:
    """Compute optimal integer axial split planes ``(0, j_1, ..., nz)`` for ``cell_weights``."""

    w = np.asarray(cell_weights, dtype=np.float64)
    if w.ndim != 1 or w.size == 0:
        raise PIC2DValidationError("cell_weights must be a non-empty 1-D array")
    if not np.isfinite(w).all() or np.any(w < 0.0):
        raise PIC2DValidationError("cell_weights must be finite and non-negative")
    p = _integer("num_ranks", num_ranks, 1)
    nz = int(w.shape[0])
    mc = _integer("min_cells", min_cells, 1)
    if p * mc > nz:
        raise PIC2DValidationError(
            f"cannot place {p} slabs of width >= {mc} inside {nz} axial cells"
        )
    floor = _nonnegative("cell_work_floor", cell_work_floor)
    if p == 1:
        return (0, nz)

    eff = w + floor
    if float(eff.sum()) <= 0.0:
        return _uniform_splits(nz, p)

    cdf = np.zeros(nz + 1, dtype=np.float64)
    cdf[1:] = np.cumsum(eff)

    cand_q = _quantile_splits(cdf, p, mc)
    cand_m = _minimax_splits(cdf, p, mc)
    if _evaluate_splits_cost(cdf, cand_m) < _evaluate_splits_cost(cdf, cand_q):
        return cand_m
    return cand_q


class AxialDomainDecomposition:
    """Exact 1D axial (``z``) slab domain decomposition for multi-GPU PIC scaling."""

    def __init__(
        self,
        grid: Grid2D,
        config: DomainDecompConfig,
        *,
        z_splits: Sequence[int] | None = None,
        communicator: CommunicatorBackend | None = None,
    ) -> None:
        self.grid = grid
        self.config = config
        self._communicator: CommunicatorBackend = (
            LocalInMemoryCommunicator(config.num_ranks) if communicator is None else communicator
        )
        if self._communicator.num_ranks != config.num_ranks:
            raise PIC2DValidationError(
                f"communicator.num_ranks ({self._communicator.num_ranks}) != "
                f"config.num_ranks ({config.num_ranks})"
            )
        nz = grid.axial_cells
        if z_splits is None:
            validated = _uniform_splits(nz, config.num_ranks)
        else:
            validated = _validate_splits(z_splits, nz, config.num_ranks)
        self._z_splits: tuple[int, ...] = validated
        self._slabs: tuple[SubdomainSlab, ...] = self._build_slabs(validated)

    @property
    def communicator(self) -> CommunicatorBackend:
        return self._communicator

    @property
    def num_ranks(self) -> int:
        return self.config.num_ranks

    @property
    def z_splits(self) -> tuple[int, ...]:
        """Axial cell split boundaries ``(0, j_1, ..., j_{P-1}, nz)``."""

        return self._z_splits

    @property
    def split_planes_z_m(self) -> np.ndarray:
        """Physical ``z`` coordinates of internal split planes (length ``num_ranks - 1``)."""

        z0 = self.grid.geometry.z_min_m
        dz = self.grid.dz_m
        return z0 + np.asarray(self._z_splits[1:-1], dtype=np.float64) * dz

    @property
    def slabs(self) -> tuple[SubdomainSlab, ...]:
        """Subdomain descriptors for all ranks ``0 .. num_ranks - 1``."""

        return self._slabs

    def slab(self, rank: int) -> SubdomainSlab:
        r = _integer("rank", rank, 0)
        if r >= self.num_ranks:
            raise PIC2DValidationError(f"rank {r} out of range for num_ranks={self.num_ranks}")
        return self._slabs[r]

    def _build_slabs(self, splits: tuple[int, ...]) -> tuple[SubdomainSlab, ...]:
        p = self.num_ranks
        h = self.config.halo_cells
        z0 = self.grid.geometry.z_min_m
        dz = self.grid.dz_m

        # Canonical node counts: rank r < P-1 owns [j_start, j_end); rank P-1 owns [j_start, nz].
        canonical_counts = [
            (splits[r + 1] - splits[r]) + (1 if r == p - 1 else 0)
            for r in range(p)
        ]

        slabs: list[SubdomainSlab] = []
        for r in range(p):
            j_start = splits[r]
            j_end = splits[r + 1]
            # Clamp halos to immediate neighbor's canonical ownership so every
            # exchange and fold completes in a single nearest-neighbor round.
            left_halo = 0 if r == 0 else min(h, canonical_counts[r - 1])
            right_halo = 0 if r == p - 1 else min(h, canonical_counts[r + 1] - 1)
            can_start = j_start
            can_end = j_end + (1 if r == p - 1 else 0)
            loc_start = j_start - left_halo
            loc_end = j_end + right_halo + 1
            slabs.append(
                SubdomainSlab(
                    rank=r,
                    z_cell_start=j_start,
                    z_cell_end=j_end,
                    left_halo=left_halo,
                    right_halo=right_halo,
                    canonical_node_start=can_start,
                    canonical_node_end=can_end,
                    local_node_start=loc_start,
                    local_node_end=loc_end,
                    z_min_m=z0 + j_start * dz,
                    z_max_m=z0 + j_end * dz,
                )
            )
        return tuple(slabs)

    def update_splits(self, new_splits: Sequence[int]) -> tuple[int, ...]:
        """Update axial split planes and rebuild slab descriptors."""

        validated = _validate_splits(new_splits, self.grid.axial_cells, self.num_ranks)
        self._z_splits = validated
        self._slabs = self._build_slabs(validated)
        return validated

    def owner_rank(self, z_m: np.ndarray) -> np.ndarray:
        """Return unique owner rank in ``0 .. num_ranks - 1`` for every axial position ``z_m``."""

        z = np.asarray(z_m, dtype=np.float64)
        if not np.isfinite(z).all():
            raise PIC2DValidationError("z_m must contain only finite values")
        if self.num_ranks == 1:
            return np.zeros(z.shape, dtype=np.int64)
        return np.searchsorted(self.split_planes_z_m, z, side="right").astype(np.int64)

    def partition_particles(
        self,
        particles: ParticleArrays,
        *,
        extra_fields: Mapping[str, np.ndarray] | None = None,
    ) -> tuple[list[ParticleArrays], list[dict[str, np.ndarray]] | None]:
        """Partition a global ``ParticleArrays`` onto ranks according to ``z_splits``."""

        owners = self.owner_rank(particles.z_m)
        extra_validated: dict[str, np.ndarray] | None = None
        if extra_fields is not None:
            extra_validated = {}
            for key, arr in extra_fields.items():
                a = np.asarray(arr)
                if a.ndim != 1 or a.shape[0] != particles.count:
                    raise PIC2DValidationError(
                        f"extra_fields[{key!r}] must be 1-D with length {particles.count}"
                    )
                extra_validated[key] = a

        out_particles: list[ParticleArrays] = []
        out_extra: list[dict[str, np.ndarray]] | None = [] if extra_validated is not None else None
        for r in range(self.num_ranks):
            mask = owners == r
            out_particles.append(particles.select(mask))
            if out_extra is not None and extra_validated is not None:
                out_extra.append({k: v[mask].copy() for k, v in extra_validated.items()})
        return out_particles, out_extra

    def _validate_local_arrays(self, local_arrays: Sequence[np.ndarray], name: str) -> tuple[int, tuple[int, ...]]:
        if len(local_arrays) != self.num_ranks:
            raise PIC2DValidationError(
                f"{name} must provide one array per rank ({self.num_ranks}), got {len(local_arrays)}"
            )
        nr_nodes = self.grid.radial_cells + 1
        ref_arr = np.asarray(local_arrays[0])
        if ref_arr.ndim < 2:
            raise PIC2DValidationError(f"{name} arrays must have at least 2 dimensions (nr+1, local_nz, ...)")
        trailing = ref_arr.shape[2:]
        for r, arr in enumerate(local_arrays):
            a = np.asarray(arr)
            expected = (nr_nodes, self._slabs[r].local_node_count, *trailing)
            if a.shape != expected:
                raise PIC2DValidationError(
                    f"{name}[{r}] has shape {a.shape}, expected {expected}"
                )
        return nr_nodes, trailing

    def scatter_global_field(self, global_field: np.ndarray) -> list[np.ndarray]:
        """Slice a global ``(nr+1, nz+1, ...)`` array into per-rank local buffers with halos."""

        arr = np.asarray(global_field)
        if arr.ndim < 2 or arr.shape[:2] != self.grid.node_shape:
            raise PIC2DValidationError(
                f"global_field must have leading shape {self.grid.node_shape}, got {arr.shape}"
            )
        return [
            np.ascontiguousarray(arr[:, s.global_local_slice, ...]).copy()
            for s in self._slabs
        ]

    def assemble_global_field(self, local_fields: Sequence[np.ndarray]) -> np.ndarray:
        """Assemble a global ``(nr+1, nz+1, ...)`` array from each rank's canonical owned nodes."""

        self._validate_local_arrays(local_fields, "local_fields")
        pieces = [
            np.asarray(local_fields[r])[:, self._slabs[r].canonical_local_slice, ...]
            for r in range(self.num_ranks)
        ]
        return np.ascontiguousarray(np.concatenate(pieces, axis=1))

    def exchange_field_halos(self, local_fields: Sequence[np.ndarray]) -> list[np.ndarray]:
        """Populate every rank's left/right ghost-cell and interface halos from neighbor owners.

        Works identically for 2D ``(nr+1, local_nz)`` and 3D
        ``(nr+1, local_nz, n_theta)`` node arrays.  Returns new per-rank arrays
        with canonical owned slices preserved and halo slices synchronized.
        """

        self._validate_local_arrays(local_fields, "local_fields")
        p = self.num_ranks
        out = [np.ascontiguousarray(arr).copy() for arr in local_fields]
        if p == 1:
            return out

        send_to_left: list[np.ndarray | None] = [None] * p
        send_to_right: list[np.ndarray | None] = [None] * p

        for r in range(p):
            s = self._slabs[r]
            can_start_loc = s.left_halo
            can_end_loc = can_start_loc + s.canonical_node_count

            # Rank r sends its leftmost (1 + right_halo_{r-1}) canonical nodes to rank r - 1
            if r > 0:
                width_for_left = 1 + self._slabs[r - 1].right_halo
                send_to_left[r] = out[r][:, can_start_loc : can_start_loc + width_for_left, ...]

            # Rank r sends its rightmost left_halo_{r+1} canonical nodes to rank r + 1
            if r < p - 1:
                width_for_right = self._slabs[r + 1].left_halo
                send_to_right[r] = out[r][:, can_end_loc - width_for_right : can_end_loc, ...]

        recv_from_left, recv_from_right = self._communicator.send_recv_neighbors(
            send_to_left, send_to_right
        )

        for r in range(p):
            s = self._slabs[r]
            if r > 0 and recv_from_left[r] is not None:
                out[r][:, : s.left_halo, ...] = recv_from_left[r]
            if r < p - 1 and recv_from_right[r] is not None:
                can_end_loc = s.left_halo + s.canonical_node_count
                out[r][:, can_end_loc:, ...] = recv_from_right[r]
        return out

    def fold_charge_halos(
        self,
        local_charges: Sequence[np.ndarray],
        *,
        sync_halos: bool = False,
    ) -> list[np.ndarray]:
        """Additively fold ghost-cell and shared-interface charge deposits into canonical owners.

        After folding:

        * Each rank's ``canonical_local_slice`` holds the exact total global
          charge deposited onto those nodes (matching a single-rank global
          deposit to machine precision).
        * When ``sync_halos=False`` (default), sent halo/interface slices are
          zeroed so ``sum(q.sum() for q in folded)`` equals the exact global
          charge with zero double-counting.
        * When ``sync_halos=True``, a subsequent :meth:`exchange_field_halos`
          mirrors the finalized canonical values back into every halo cell.
        """

        self._validate_local_arrays(local_charges, "local_charges")
        p = self.num_ranks
        out = [np.ascontiguousarray(arr).copy() for arr in local_charges]
        if p == 1:
            return out

        send_to_left: list[np.ndarray | None] = [None] * p
        send_to_right: list[np.ndarray | None] = [None] * p

        for r in range(p):
            s = self._slabs[r]
            can_end_loc = s.left_halo + s.canonical_node_count
            if r > 0 and s.left_halo > 0:
                send_to_left[r] = out[r][:, : s.left_halo, ...].copy()
                out[r][:, : s.left_halo, ...] = 0.0
            if r < p - 1:
                send_to_right[r] = out[r][:, can_end_loc:, ...].copy()
                out[r][:, can_end_loc:, ...] = 0.0

        recv_from_left, recv_from_right = self._communicator.send_recv_neighbors(
            send_to_left, send_to_right
        )

        for r in range(p):
            s = self._slabs[r]
            can_start_loc = s.left_halo
            can_end_loc = can_start_loc + s.canonical_node_count
            if r > 0 and recv_from_left[r] is not None:
                width = recv_from_left[r].shape[1]
                out[r][:, can_start_loc : can_start_loc + width, ...] += recv_from_left[r]
            if r < p - 1 and recv_from_right[r] is not None:
                width = recv_from_right[r].shape[1]
                out[r][:, can_end_loc - width : can_end_loc, ...] += recv_from_right[r]

        if sync_halos:
            return self.exchange_field_halos(out)
        return out

    def deposit_local_charge_2d(
        self,
        rank: int,
        species: Species2D,
        particles: ParticleArrays,
        *,
        fixed_point: bool = False,
    ) -> np.ndarray:
        """Deposit one rank's particles onto its local 2D ``(nr+1, local_nz)`` slab buffer."""

        s = self.slab(rank)
        shape = (self.grid.radial_cells + 1, s.local_node_count)
        if particles.count == 0:
            return np.zeros(shape, dtype=np.float64)

        i, j_global, weights = bilinear_weights(self.grid, particles.r_m, particles.z_m)
        j_loc = j_global - s.local_node_start
        if np.any(j_loc < 0) or np.any(j_loc + 1 >= s.local_node_count):
            raise PIC2DValidationError(
                f"rank {rank} has particles outside its local slab+halo axial node window "
                f"[{s.local_node_start}, {s.local_node_end}); call migrate_particles first"
            )

        per_particle = species.charge_c * species.macro_weight
        wm = particles.weight_mult
        qm = None if particles.charge_state is None else np.maximum(particles.charge_state, 1).astype(np.int64)
        if fixed_point:
            acc = np.zeros(shape, dtype=np.int64)
            for di, dj, weight in ((0, 0, weights[0]), (1, 0, weights[1]), (0, 1, weights[2]), (1, 1, weights[3])):
                w_eff = weight if wm is None else (weight * wm)
                counts = np.rint(w_eff * FIXED_POINT_SCALE_2D).astype(np.int64)
                if qm is not None:
                    counts = counts * qm
                np.add.at(acc, (i + di, j_loc + dj), counts)
            return acc.astype(np.float64) * (per_particle / FIXED_POINT_SCALE_2D)

        charge = np.zeros(shape, dtype=np.float64)
        scale_arr: float | np.ndarray = 1.0
        if wm is not None:
            scale_arr = wm
        if qm is not None:
            scale_arr = scale_arr * qm.astype(np.float64)
        for di, dj, weight in ((0, 0, weights[0]), (1, 0, weights[1]), (0, 1, weights[2]), (1, 1, weights[3])):
            np.add.at(charge, (i + di, j_loc + dj), weight * per_particle * scale_arr)
        return charge

    def deposit_local_charge_3d(
        self,
        rank: int,
        r_m: np.ndarray,
        z_m: np.ndarray,
        theta_rad: np.ndarray,
        particle_charge_c: np.ndarray | float,
        *,
        n_theta: int,
        sector_fraction: float = 1.0,
        fixed_point: bool = False,
    ) -> np.ndarray:
        """Deposit one rank's 3D particles onto its local ``(nr+1, local_nz, n_theta)`` buffer."""

        s = self.slab(rank)
        i, j_global, k0, k1, weights = _trilinear_indices_and_weights(
            self.grid, r_m, z_m, theta_rad, n_theta=n_theta, sector_fraction=sector_fraction
        )
        shape = (self.grid.radial_cells + 1, s.local_node_count, int(n_theta))
        if i.size == 0:
            return np.zeros(shape, dtype=np.float64)
        j_loc = j_global - s.local_node_start
        if np.any(j_loc < 0) or np.any(j_loc + 1 >= s.local_node_count):
            raise PIC2DValidationError(
                f"rank {rank} has 3D particles outside its local slab+halo axial node window"
            )
        q_arr = np.asarray(particle_charge_c, dtype=np.float64)
        if q_arr.ndim == 0:
            q_scalar = float(q_arr)
            q_vec: np.ndarray | None = None
        elif q_arr.ndim == 1 and q_arr.shape[0] == i.size:
            q_scalar = 1.0
            q_vec = q_arr
        else:
            raise PIC2DValidationError("particle_charge_c must be scalar or match particle count")

        corners = (
            (0, 0, k0, weights[0]),
            (1, 0, k0, weights[1]),
            (0, 1, k0, weights[2]),
            (1, 1, k0, weights[3]),
            (0, 0, k1, weights[4]),
            (1, 0, k1, weights[5]),
            (0, 1, k1, weights[6]),
            (1, 1, k1, weights[7]),
        )
        if fixed_point and q_vec is None:
            acc = np.zeros(shape, dtype=np.int64)
            for di, dj, kk, w in corners:
                counts = np.rint(w * FIXED_POINT_SCALE_3D).astype(np.int64)
                np.add.at(acc, (i + di, j_loc + dj, kk), counts)
            return acc.astype(np.float64) * (q_scalar / FIXED_POINT_SCALE_3D)

        charge = np.zeros(shape, dtype=np.float64)
        scale = q_scalar if q_vec is None else q_vec
        for di, dj, kk, w in corners:
            np.add.at(charge, (i + di, j_loc + dj, kk), w * scale)
        return charge

    def migrate_particles(
        self,
        rank_particles: Sequence[ParticleArrays],
        *,
        extra_fields: Sequence[Mapping[str, np.ndarray]] | None = None,
    ) -> MigrationResult:
        """Route particles across rank boundaries to their exact owner ranks with zero loss.

        Supports arbitrary multi-rank jumps (including after dynamic split-plane
        rebalancing) and optional extra per-particle arrays (e.g., ``theta_rad``
        or particle IDs).
        """

        p = self.num_ranks
        if len(rank_particles) != p:
            raise PIC2DValidationError(
                f"rank_particles must have length {p}, got {len(rank_particles)}"
            )
        has_extra = extra_fields is not None
        extra_keys: tuple[str, ...] = ()
        if has_extra:
            assert extra_fields is not None
            if len(extra_fields) != p:
                raise PIC2DValidationError(
                    f"extra_fields must have length {p}, got {len(extra_fields)}"
                )
            extra_keys = tuple(sorted(extra_fields[0].keys()))
            for r in range(p):
                if tuple(sorted(extra_fields[r].keys())) != extra_keys:
                    raise PIC2DValidationError("extra_fields keys must match across all ranks")
                for k in extra_keys:
                    arr = np.asarray(extra_fields[r][k])
                    if arr.ndim != 1 or arr.shape[0] != rank_particles[r].count:
                        raise PIC2DValidationError(
                            f"extra_fields[{r}][{k!r}] length mismatch with particle count"
                        )

        any_charge_state = any(rp.charge_state is not None for rp in rank_particles)
        any_weight_mult = any(rp.weight_mult is not None for rp in rank_particles)

        stay_particles: list[ParticleArrays] = []
        stay_extra: list[dict[str, np.ndarray]] = []
        outbound: list[dict[int, dict[str, np.ndarray]]] = [{} for _ in range(p)]
        transfer_matrix = np.zeros((p, p), dtype=np.int64)

        for src in range(p):
            rp = rank_particles[src]
            owners = self.owner_rank(rp.z_m)
            stay_mask = owners == src
            stay_particles.append(rp.select(stay_mask))
            transfer_matrix[src, src] = int(np.count_nonzero(stay_mask))
            if has_extra:
                assert extra_fields is not None
                stay_extra.append({k: np.asarray(extra_fields[src][k])[stay_mask].copy() for k in extra_keys})

            if int(transfer_matrix[src, src]) == rp.count:
                continue

            q_src = (
                None
                if not any_charge_state
                else (
                    np.ones(rp.count, dtype=np.int32)
                    if rp.charge_state is None
                    else rp.charge_state
                )
            )
            w_src = (
                None
                if not any_weight_mult
                else (
                    np.ones(rp.count, dtype=np.float64)
                    if rp.weight_mult is None
                    else rp.weight_mult
                )
            )
            for dst in range(p):
                if dst == src:
                    continue
                mask = owners == dst
                cnt = int(np.count_nonzero(mask))
                if cnt == 0:
                    continue
                transfer_matrix[src, dst] = cnt
                payload: dict[str, np.ndarray] = {
                    "r_m": rp.r_m[mask],
                    "z_m": rp.z_m[mask],
                    "vr_m_per_s": rp.vr_m_per_s[mask],
                    "vt_m_per_s": rp.vt_m_per_s[mask],
                    "vz_m_per_s": rp.vz_m_per_s[mask],
                }
                if q_src is not None:
                    payload["charge_state"] = q_src[mask]
                if w_src is not None:
                    payload["weight_mult"] = w_src[mask]
                if has_extra:
                    assert extra_fields is not None
                    for k in extra_keys:
                        payload[f"__extra__{k}"] = np.asarray(extra_fields[src][k])[mask]
                outbound[src][dst] = payload

        inbound = self._communicator.alltoall_particles(outbound)

        out_particles: list[ParticleArrays] = []
        out_extra: list[dict[str, np.ndarray]] | None = [] if has_extra else None

        for dst in range(p):
            base = stay_particles[dst]
            chunks_r = [base.r_m]
            chunks_z = [base.z_m]
            chunks_vr = [base.vr_m_per_s]
            chunks_vt = [base.vt_m_per_s]
            chunks_vz = [base.vz_m_per_s]
            chunks_q: list[np.ndarray] | None = (
                [np.ones(base.count, dtype=np.int32) if base.charge_state is None else base.charge_state]
                if any_charge_state
                else None
            )
            chunks_w: list[np.ndarray] | None = (
                [np.ones(base.count, dtype=np.float64) if base.weight_mult is None else base.weight_mult]
                if any_weight_mult
                else None
            )
            chunks_extra: dict[str, list[np.ndarray]] | None = (
                {k: [stay_extra[dst][k]] for k in extra_keys} if has_extra else None
            )

            for src in sorted(inbound[dst].keys()):
                pkt = inbound[dst][src]
                chunks_r.append(pkt["r_m"])
                chunks_z.append(pkt["z_m"])
                chunks_vr.append(pkt["vr_m_per_s"])
                chunks_vt.append(pkt["vt_m_per_s"])
                chunks_vz.append(pkt["vz_m_per_s"])
                if chunks_q is not None:
                    chunks_q.append(pkt["charge_state"])
                if chunks_w is not None:
                    chunks_w.append(pkt["weight_mult"])
                if chunks_extra is not None:
                    for k in extra_keys:
                        chunks_extra[k].append(pkt[f"__extra__{k}"])

            out_particles.append(
                ParticleArrays(
                    np.concatenate(chunks_r),
                    np.concatenate(chunks_z),
                    np.concatenate(chunks_vr),
                    np.concatenate(chunks_vt),
                    np.concatenate(chunks_vz),
                    None if chunks_q is None else np.concatenate(chunks_q),
                    None if chunks_w is None else np.concatenate(chunks_w),
                )
            )
            if out_extra is not None and chunks_extra is not None:
                out_extra.append({k: np.concatenate(chunks_extra[k]) for k in extra_keys})

        migrated = int(transfer_matrix.sum() - np.trace(transfer_matrix))
        return MigrationResult(
            rank_particles=out_particles,
            extra_fields=out_extra,
            migrated_count=migrated,
            transfer_matrix=transfer_matrix,
        )

    def axial_particle_histogram(self, rank_particles: Sequence[ParticleArrays]) -> np.ndarray:
        """Compute global axial cell particle histogram via ``communicator.allreduce_sum``."""

        if len(rank_particles) != self.num_ranks:
            raise PIC2DValidationError(
                f"rank_particles must have length {self.num_ranks}, got {len(rank_particles)}"
            )
        nz = self.grid.axial_cells
        z_min = self.grid.geometry.z_min_m
        dz = self.grid.dz_m
        local_hists: list[np.ndarray] = []
        for rp in rank_particles:
            hist = np.zeros(nz, dtype=np.int64)
            if rp.count > 0:
                j = np.clip(np.floor((rp.z_m - z_min) / dz).astype(np.int64), 0, nz - 1)
                np.add.at(hist, j, 1)
            local_hists.append(hist)
        return self._communicator.allreduce_sum(local_hists)

    def rebalance_splits(
        self,
        rank_particles: Sequence[ParticleArrays],
        *,
        min_slab_cells: int = 1,
        cell_work_floor: float = 0.0,
        max_shift_cells: int | None = None,
    ) -> tuple[int, ...]:
        """Compute and apply dynamic load-balanced ``z_splits`` from current particle distribution."""

        hist = self.axial_particle_histogram(rank_particles)
        target = compute_balanced_splits(
            hist,
            self.num_ranks,
            min_cells=min_slab_cells,
            cell_work_floor=cell_work_floor,
        )
        if max_shift_cells is not None:
            shift = _integer("max_shift_cells", max_shift_cells, 1)
            nz = self.grid.axial_cells
            p = self.num_ranks
            mc = _integer("min_slab_cells", min_slab_cells, 1)
            cur = self._z_splits
            bounded = [0]
            for k in range(1, p):
                step = int(np.clip(target[k] - cur[k], -shift, shift))
                cand = cur[k] + step
                lo = bounded[-1] + mc
                hi = nz - (p - k) * mc
                bounded.append(int(np.clip(cand, lo, hi)))
            bounded.append(nz)
            target = tuple(bounded)
        return self.update_splits(target)

    def rebalance_and_migrate(
        self,
        rank_particles: Sequence[ParticleArrays],
        *,
        extra_fields: Sequence[Mapping[str, np.ndarray]] | None = None,
        min_slab_cells: int = 1,
        cell_work_floor: float = 0.0,
        max_shift_cells: int | None = None,
    ) -> RebalanceResult:
        """Dynamically rebalance ``z_splits`` and migrate all particles to their new owners."""

        old_splits = self._z_splits
        counts_before = self._communicator.allgather_scalars(
            [float(rp.count) for rp in rank_particles]
        ).astype(np.int64)
        imb_before = load_imbalance(counts_before)

        new_splits = self.rebalance_splits(
            rank_particles,
            min_slab_cells=min_slab_cells,
            cell_work_floor=cell_work_floor,
            max_shift_cells=max_shift_cells,
        )
        migration = self.migrate_particles(rank_particles, extra_fields=extra_fields)
        counts_after = self._communicator.allgather_scalars(
            [float(rp.count) for rp in migration.rank_particles]
        ).astype(np.int64)
        imb_after = load_imbalance(counts_after)
        return RebalanceResult(
            old_splits=old_splits,
            new_splits=new_splits,
            counts_before=counts_before,
            counts_after=counts_after,
            imbalance_before=imb_before,
            imbalance_after=imb_after,
            migration=migration,
        )

    def exchange_field_halos_device(
        self,
        local_fields: Any,
        *,
        in_place: bool = False,
    ) -> Any:
        """Device-to-device halo exchange for 2D ``(nr+1, local_nz)`` or 3D ``(nr+1, local_nz, n_theta)`` buffers.

        Accepts either:
        * a single rank's device buffer (SPMD mode on :class:`NCCLCommunicator` or ``num_ranks == 1``), or
        * a sequence of ``num_ranks`` device buffers (in-process multi-rank mode on
          :class:`LocalInMemoryCommunicator`).

        Preserves Warp CUDA arrays, PyTorch tensors, CuPy arrays, and NumPy arrays.
        """

        nr_nodes = self.grid.radial_cells + 1
        if _is_single_buffer(local_fields):
            r = self._communicator.rank
            shape = _buffer_shape(local_fields)
            if len(shape) < 2 or shape[0] != nr_nodes or shape[1] != self._slabs[r].local_node_count:
                raise PIC2DValidationError(
                    f"local_fields for rank {r} has shape {shape}, expected "
                    f"({nr_nodes}, {self._slabs[r].local_node_count}, ...)"
                )
            return self._communicator.exchange_field_halos_device(
                local_fields, self._slabs, in_place=in_place
            )

        if len(local_fields) != self.num_ranks:
            raise PIC2DValidationError(
                f"local_fields must provide one buffer per rank ({self.num_ranks}), got {len(local_fields)}"
            )
        ref_shape = _buffer_shape(local_fields[0])
        if len(ref_shape) < 2:
            raise PIC2DValidationError("local_fields buffers must have at least 2 dimensions")
        trailing = ref_shape[2:]
        for r, buf in enumerate(local_fields):
            expected = (nr_nodes, self._slabs[r].local_node_count, *trailing)
            if _buffer_shape(buf) != expected:
                raise PIC2DValidationError(f"local_fields[{r}] has shape {_buffer_shape(buf)}, expected {expected}")
        return self._communicator.exchange_field_halos_device(
            local_fields, self._slabs, in_place=in_place
        )

    def fold_charge_halos_device(
        self,
        local_charges: Any,
        *,
        sync_halos: bool = False,
    ) -> Any:
        """Device-side additive charge-halo folding (SPMD single buffer or multi-rank sequence)."""

        p = self.num_ranks
        nr_nodes = self.grid.radial_cells + 1
        if _is_single_buffer(local_charges):
            r = self._communicator.rank
            s = self._slabs[r]
            out = _copy_device_buffer(local_charges)
            if p == 1:
                return out
            shape = _buffer_shape(out)
            if len(shape) < 2 or shape[0] != nr_nodes or shape[1] != s.local_node_count:
                raise PIC2DValidationError(
                    f"local_charges for rank {r} has shape {shape}, expected ({nr_nodes}, {s.local_node_count}, ...)"
                )
            trailing = shape[2:]
            can_start_loc = s.left_halo
            can_end_loc = can_start_loc + s.canonical_node_count
            send_left = None
            recv_left_shape = None
            if r > 0:
                if s.left_halo > 0:
                    send_left = _extract_axial_slice_device(out, 0, s.left_halo)
                    _zero_axial_slice_device(out, 0, s.left_halo)
                # Rank r-1 sends its right halo + shared interface (width = 1 + right_halo_{r-1})
                w_from_left = 1 + self._slabs[r - 1].right_halo
                recv_left_shape = (nr_nodes, w_from_left, *trailing)
            send_right = None
            recv_right_shape = None
            if r < p - 1:
                send_right = _extract_axial_slice_device(out, can_end_loc, shape[1])
                _zero_axial_slice_device(out, can_end_loc, shape[1])
                w_from_right = self._slabs[r + 1].left_halo
                if w_from_right > 0:
                    recv_right_shape = (nr_nodes, w_from_right, *trailing)

            recv_left, recv_right = self._communicator.send_recv_neighbors_device(
                send_left,
                send_right,
                recv_left_shape=recv_left_shape,
                recv_right_shape=recv_right_shape,
                dtype=_buffer_numpy_dtype(out),
            )
            if r > 0 and recv_left is not None:
                width = _buffer_shape(recv_left)[1]
                _add_axial_slice_device(out, can_start_loc, can_start_loc + width, recv_left)
            if r < p - 1 and recv_right is not None:
                width = _buffer_shape(recv_right)[1]
                _add_axial_slice_device(out, can_end_loc - width, can_end_loc, recv_right)
            if sync_halos:
                return self.exchange_field_halos_device(out, in_place=True)
            return out

        # Multi-rank sequence path
        if len(local_charges) != p:
            raise PIC2DValidationError(f"local_charges must have length {p}, got {len(local_charges)}")
        out_list = [_copy_device_buffer(buf) for buf in local_charges]
        if p == 1:
            return out_list
        send_to_left: list[Any] = [None] * p
        send_to_right: list[Any] = [None] * p
        for r in range(p):
            s = self._slabs[r]
            can_end_loc = s.left_halo + s.canonical_node_count
            if r > 0 and s.left_halo > 0:
                send_to_left[r] = _extract_axial_slice_device(out_list[r], 0, s.left_halo)
                _zero_axial_slice_device(out_list[r], 0, s.left_halo)
            if r < p - 1:
                send_to_right[r] = _extract_axial_slice_device(
                    out_list[r], can_end_loc, _buffer_shape(out_list[r])[1]
                )
                _zero_axial_slice_device(out_list[r], can_end_loc, _buffer_shape(out_list[r])[1])

        recv_from_left, recv_from_right = self._communicator.send_recv_neighbors_device(
            send_to_left, send_to_right
        )
        for r in range(p):
            s = self._slabs[r]
            can_start_loc = s.left_halo
            can_end_loc = can_start_loc + s.canonical_node_count
            if r > 0 and recv_from_left[r] is not None:
                width = _buffer_shape(recv_from_left[r])[1]
                _add_axial_slice_device(out_list[r], can_start_loc, can_start_loc + width, recv_from_left[r])
            if r < p - 1 and recv_from_right[r] is not None:
                width = _buffer_shape(recv_from_right[r])[1]
                _add_axial_slice_device(out_list[r], can_end_loc - width, can_end_loc, recv_from_right[r])
        if sync_halos:
            return self.exchange_field_halos_device(out_list, in_place=True)
        return out_list

    def exchange_particles_device(
        self,
        rank_particles: Any,
        *,
        extra_fields: Any = None,
    ) -> MigrationResult | DeviceMigrationResult:
        """Two-phase device-side particle migration (count exchange + packed SoA transfer).

        Supports:
        * **SPMD single-rank mode** (e.g. :class:`NCCLCommunicator` with ``torch_nccl`` /
          ``torch_gloo`` / ``cupy_nccl``): ``rank_particles`` is this rank's
          :class:`ParticleArrays` or mapping of 1-D device buffers (``r_m``, ``z_m``, ...).
          Returns :class:`DeviceMigrationResult`.
        * **Multi-rank in-process mode** (:class:`LocalInMemoryCommunicator`):
          ``rank_particles`` is a length-``num_ranks`` sequence of :class:`ParticleArrays`
          (returns :class:`MigrationResult`) or sequence of device buffer dicts (returns
          :class:`DeviceMigrationResult`).
        """

        p = self.num_ranks
        bytes_before = int(getattr(self._communicator, "bytes_transferred", 0))

        # --- SPMD single-rank path ---
        if isinstance(rank_particles, ParticleArrays) or isinstance(rank_particles, Mapping):
            r = self._communicator.rank
            is_pa = isinstance(rank_particles, ParticleArrays)
            if is_pa:
                rp: ParticleArrays = rank_particles
                has_extra = extra_fields is not None
                extra_keys = tuple(sorted(extra_fields.keys())) if has_extra else ()
                z_arr = rp.z_m
                n_local = rp.count
                field_dtypes: dict[str, np.dtype[Any]] = {
                    "r_m": np.dtype(np.float64),
                    "z_m": np.dtype(np.float64),
                    "vr_m_per_s": np.dtype(np.float64),
                    "vt_m_per_s": np.dtype(np.float64),
                    "vz_m_per_s": np.dtype(np.float64),
                }
                has_q = rp.charge_state is not None
                has_w = rp.weight_mult is not None
                if has_q:
                    field_dtypes["charge_state"] = np.dtype(np.int32)
                if has_w:
                    field_dtypes["weight_mult"] = np.dtype(np.float64)
                if has_extra:
                    for k in extra_keys:
                        field_dtypes[f"__extra__{k}"] = _buffer_numpy_dtype(extra_fields[k])

                owners = self.owner_rank(z_arr)
                stay_mask = owners == r
                stay_pa = rp.select(stay_mask)
                stay_extra = (
                    {k: _buffer_to_numpy(extra_fields[k])[stay_mask].copy() for k in extra_keys}
                    if has_extra
                    else None
                )
                outbound_r: dict[int, dict[str, np.ndarray]] = {}
                send_counts = np.zeros(p, dtype=np.int64)
                send_counts[r] = int(np.count_nonzero(stay_mask))
                for dst in range(p):
                    if dst == r:
                        continue
                    mask = owners == dst
                    cnt = int(np.count_nonzero(mask))
                    if cnt == 0:
                        continue
                    send_counts[dst] = cnt
                    pkt: dict[str, np.ndarray] = {
                        "r_m": rp.r_m[mask],
                        "z_m": rp.z_m[mask],
                        "vr_m_per_s": rp.vr_m_per_s[mask],
                        "vt_m_per_s": rp.vt_m_per_s[mask],
                        "vz_m_per_s": rp.vz_m_per_s[mask],
                    }
                    if has_q and rp.charge_state is not None:
                        pkt["charge_state"] = rp.charge_state[mask]
                    if has_w and rp.weight_mult is not None:
                        pkt["weight_mult"] = rp.weight_mult[mask]
                    if has_extra:
                        for k in extra_keys:
                            pkt[f"__extra__{k}"] = _buffer_to_numpy(extra_fields[k])[mask]
                    outbound_r[dst] = pkt

                inbound_r = self._communicator.exchange_particles_device(
                    outbound_r, field_dtypes=field_dtypes
                )
                recv_counts = np.zeros(p, dtype=np.int64)
                recv_counts[r] = stay_pa.count
                chunks_r = [stay_pa.r_m]
                chunks_z = [stay_pa.z_m]
                chunks_vr = [stay_pa.vr_m_per_s]
                chunks_vt = [stay_pa.vt_m_per_s]
                chunks_vz = [stay_pa.vz_m_per_s]
                chunks_q = [stay_pa.charge_state] if (has_q and stay_pa.charge_state is not None) else None
                chunks_w = [stay_pa.weight_mult] if (has_w and stay_pa.weight_mult is not None) else None
                chunks_ex = (
                    {k: [stay_extra[k]] for k in extra_keys}
                    if (has_extra and stay_extra is not None)
                    else None
                )
                for src in sorted(inbound_r.keys()):
                    pkt = inbound_r[src]
                    arr_r = _buffer_to_numpy(pkt["r_m"])
                    recv_counts[src] = int(arr_r.shape[0])
                    chunks_r.append(arr_r)
                    chunks_z.append(_buffer_to_numpy(pkt["z_m"]))
                    chunks_vr.append(_buffer_to_numpy(pkt["vr_m_per_s"]))
                    chunks_vt.append(_buffer_to_numpy(pkt["vt_m_per_s"]))
                    chunks_vz.append(_buffer_to_numpy(pkt["vz_m_per_s"]))
                    if chunks_q is not None and "charge_state" in pkt:
                        chunks_q.append(_buffer_to_numpy(pkt["charge_state"]))
                    if chunks_w is not None and "weight_mult" in pkt:
                        chunks_w.append(_buffer_to_numpy(pkt["weight_mult"]))
                    if chunks_ex is not None:
                        for k in extra_keys:
                            chunks_ex[k].append(_buffer_to_numpy(pkt[f"__extra__{k}"]))

                out_pa = ParticleArrays(
                    np.concatenate(chunks_r),
                    np.concatenate(chunks_z),
                    np.concatenate(chunks_vr),
                    np.concatenate(chunks_vt),
                    np.concatenate(chunks_vz),
                    None if chunks_q is None else np.concatenate(chunks_q),
                    None if chunks_w is None else np.concatenate(chunks_w),
                )
                out_ex = None if chunks_ex is None else {k: np.concatenate(chunks_ex[k]) for k in extra_keys}
                migrated = int(send_counts.sum() - send_counts[r])
                bytes_after = int(getattr(self._communicator, "bytes_transferred", 0))
                return DeviceMigrationResult(
                    particles=out_pa,
                    extra_fields=out_ex,
                    migrated_count=migrated,
                    send_counts=send_counts,
                    recv_counts=recv_counts,
                    transfer_matrix=None,
                    bytes_transferred=bytes_after - bytes_before,
                )

            # Single-rank device buffer dict (e.g. Warp CUDA / Torch CUDA SoA dict)
            if "z_m" not in rank_particles:
                raise PIC2DValidationError("device particle dict must contain 'z_m'")
            keys = tuple(sorted(rank_particles.keys()))
            templates = {k: rank_particles[k] for k in keys}
            np_fields = {k: _buffer_to_numpy(rank_particles[k]) for k in keys}
            field_dtypes_d = {k: np_fields[k].dtype for k in keys}
            owners = self.owner_rank(np_fields["z_m"])
            stay_mask = owners == r
            send_counts = np.zeros(p, dtype=np.int64)
            send_counts[r] = int(np.count_nonzero(stay_mask))
            outbound_d: dict[int, dict[str, Any]] = {}
            for dst in range(p):
                if dst == r:
                    continue
                mask = owners == dst
                cnt = int(np.count_nonzero(mask))
                if cnt == 0:
                    continue
                send_counts[dst] = cnt
                outbound_d[dst] = {
                    k: _numpy_to_template_buffer(np_fields[k][mask], templates[k]) for k in keys
                }
            inbound_d = self._communicator.exchange_particles_device(
                outbound_d, field_dtypes=field_dtypes_d
            )
            recv_counts = np.zeros(p, dtype=np.int64)
            recv_counts[r] = int(send_counts[r])
            chunks_d: dict[str, list[np.ndarray]] = {k: [np_fields[k][stay_mask]] for k in keys}
            for src in sorted(inbound_d.keys()):
                pkt = inbound_d[src]
                first_k = keys[0]
                recv_counts[src] = int(_buffer_shape(pkt[first_k])[0])
                for k in keys:
                    chunks_d[k].append(_buffer_to_numpy(pkt[k]))
            out_dict = {
                k: _numpy_to_template_buffer(np.concatenate(chunks_d[k]), templates[k]) for k in keys
            }
            migrated = int(send_counts.sum() - send_counts[r])
            bytes_after = int(getattr(self._communicator, "bytes_transferred", 0))
            return DeviceMigrationResult(
                particles=out_dict,
                extra_fields=None,
                migrated_count=migrated,
                send_counts=send_counts,
                recv_counts=recv_counts,
                transfer_matrix=None,
                bytes_transferred=bytes_after - bytes_before,
            )

        # --- Multi-rank in-process sequence path ---
        if len(rank_particles) != p:
            raise PIC2DValidationError(f"rank_particles must have length {p}, got {len(rank_particles)}")
        if all(isinstance(rp, ParticleArrays) for rp in rank_particles):
            # Reuse two-phase exchange_particles_device on communicator
            has_extra = extra_fields is not None
            extra_keys_m: tuple[str, ...] = ()
            if has_extra:
                if len(extra_fields) != p:
                    raise PIC2DValidationError(f"extra_fields must have length {p}")
                extra_keys_m = tuple(sorted(extra_fields[0].keys()))
            any_q = any(rp.charge_state is not None for rp in rank_particles)
            any_w = any(rp.weight_mult is not None for rp in rank_particles)
            stay_p: list[ParticleArrays] = []
            stay_e: list[dict[str, np.ndarray]] = []
            outbound_list: list[dict[int, dict[str, np.ndarray]]] = [{} for _ in range(p)]
            transfer_matrix = np.zeros((p, p), dtype=np.int64)
            for src in range(p):
                rp = rank_particles[src]
                owners = self.owner_rank(rp.z_m)
                stay_mask = owners == src
                stay_p.append(rp.select(stay_mask))
                transfer_matrix[src, src] = int(np.count_nonzero(stay_mask))
                if has_extra:
                    stay_e.append({k: _buffer_to_numpy(extra_fields[src][k])[stay_mask].copy() for k in extra_keys_m})
                q_src = (
                    None
                    if not any_q
                    else (np.ones(rp.count, dtype=np.int32) if rp.charge_state is None else rp.charge_state)
                )
                w_src = (
                    None
                    if not any_w
                    else (np.ones(rp.count, dtype=np.float64) if rp.weight_mult is None else rp.weight_mult)
                )
                for dst in range(p):
                    if dst == src:
                        continue
                    mask = owners == dst
                    cnt = int(np.count_nonzero(mask))
                    if cnt == 0:
                        continue
                    transfer_matrix[src, dst] = cnt
                    pkt = {
                        "r_m": rp.r_m[mask],
                        "z_m": rp.z_m[mask],
                        "vr_m_per_s": rp.vr_m_per_s[mask],
                        "vt_m_per_s": rp.vt_m_per_s[mask],
                        "vz_m_per_s": rp.vz_m_per_s[mask],
                    }
                    if q_src is not None:
                        pkt["charge_state"] = q_src[mask]
                    if w_src is not None:
                        pkt["weight_mult"] = w_src[mask]
                    if has_extra:
                        for k in extra_keys_m:
                            pkt[f"__extra__{k}"] = _buffer_to_numpy(extra_fields[src][k])[mask]
                    outbound_list[src][dst] = pkt
            inbound_list = self._communicator.exchange_particles_device(outbound_list)
            out_pa_list: list[ParticleArrays] = []
            out_ex_list: list[dict[str, np.ndarray]] | None = [] if has_extra else None
            for dst in range(p):
                base = stay_p[dst]
                cr = [base.r_m]
                cz = [base.z_m]
                cvr = [base.vr_m_per_s]
                cvt = [base.vt_m_per_s]
                cvz = [base.vz_m_per_s]
                cq = (
                    [np.ones(base.count, dtype=np.int32) if base.charge_state is None else base.charge_state]
                    if any_q
                    else None
                )
                cw = (
                    [np.ones(base.count, dtype=np.float64) if base.weight_mult is None else base.weight_mult]
                    if any_w
                    else None
                )
                cex = {k: [stay_e[dst][k]] for k in extra_keys_m} if has_extra else None
                for src in sorted(inbound_list[dst].keys()):
                    pkt = inbound_list[dst][src]
                    cr.append(_buffer_to_numpy(pkt["r_m"]))
                    cz.append(_buffer_to_numpy(pkt["z_m"]))
                    cvr.append(_buffer_to_numpy(pkt["vr_m_per_s"]))
                    cvt.append(_buffer_to_numpy(pkt["vt_m_per_s"]))
                    cvz.append(_buffer_to_numpy(pkt["vz_m_per_s"]))
                    if cq is not None:
                        cq.append(_buffer_to_numpy(pkt["charge_state"]))
                    if cw is not None:
                        cw.append(_buffer_to_numpy(pkt["weight_mult"]))
                    if cex is not None:
                        for k in extra_keys_m:
                            cex[k].append(_buffer_to_numpy(pkt[f"__extra__{k}"]))
                out_pa_list.append(
                    ParticleArrays(
                        np.concatenate(cr),
                        np.concatenate(cz),
                        np.concatenate(cvr),
                        np.concatenate(cvt),
                        np.concatenate(cvz),
                        None if cq is None else np.concatenate(cq),
                        None if cw is None else np.concatenate(cw),
                    )
                )
                if out_ex_list is not None and cex is not None:
                    out_ex_list.append({k: np.concatenate(cex[k]) for k in extra_keys_m})
            migrated = int(transfer_matrix.sum() - np.trace(transfer_matrix))
            return MigrationResult(
                rank_particles=out_pa_list,
                extra_fields=out_ex_list,
                migrated_count=migrated,
                transfer_matrix=transfer_matrix,
            )

        # Multi-rank sequence of device dicts (e.g. Warp CUDA SoA dicts per rank)
        keys = tuple(sorted(rank_particles[0].keys()))
        if "z_m" not in keys:
            raise PIC2DValidationError("device particle dicts must contain 'z_m'")
        templates_per_rank = [{k: rank_particles[r][k] for k in keys} for r in range(p)]
        np_per_rank = [{k: _buffer_to_numpy(rank_particles[r][k]) for k in keys} for r in range(p)]
        stay_dicts: list[dict[str, np.ndarray]] = []
        outbound_d_list: list[dict[int, dict[str, Any]]] = [{} for _ in range(p)]
        transfer_matrix = np.zeros((p, p), dtype=np.int64)
        for src in range(p):
            owners = self.owner_rank(np_per_rank[src]["z_m"])
            stay_mask = owners == src
            transfer_matrix[src, src] = int(np.count_nonzero(stay_mask))
            stay_dicts.append({k: np_per_rank[src][k][stay_mask] for k in keys})
            for dst in range(p):
                if dst == src:
                    continue
                mask = owners == dst
                cnt = int(np.count_nonzero(mask))
                if cnt == 0:
                    continue
                transfer_matrix[src, dst] = cnt
                outbound_d_list[src][dst] = {
                    k: _numpy_to_template_buffer(np_per_rank[src][k][mask], templates_per_rank[src][k])
                    for k in keys
                }
        inbound_d_list = self._communicator.exchange_particles_device(outbound_d_list)
        out_dicts: list[dict[str, Any]] = []
        for dst in range(p):
            chunks_k: dict[str, list[np.ndarray]] = {k: [stay_dicts[dst][k]] for k in keys}
            for src in sorted(inbound_d_list[dst].keys()):
                pkt = inbound_d_list[dst][src]
                for k in keys:
                    chunks_k[k].append(_buffer_to_numpy(pkt[k]))
            out_dicts.append(
                {
                    k: _numpy_to_template_buffer(np.concatenate(chunks_k[k]), templates_per_rank[dst][k])
                    for k in keys
                }
            )
        migrated = int(transfer_matrix.sum() - np.trace(transfer_matrix))
        bytes_after = int(getattr(self._communicator, "bytes_transferred", 0))
        return DeviceMigrationResult(
            particles=out_dicts,
            extra_fields=None,
            migrated_count=migrated,
            send_counts=transfer_matrix.sum(axis=1),
            recv_counts=transfer_matrix.sum(axis=0),
            transfer_matrix=transfer_matrix,
            bytes_transferred=bytes_after - bytes_before,
        )

    def allreduce_sum_device(self, local_arrays: Any, *, in_place: bool = False) -> Any:
        """Global element-wise SUM reduction across all ranks on device or host buffers."""

        return self._communicator.allreduce_sum_device(local_arrays, in_place=in_place)

    def allreduce_max_device(self, local_arrays: Any, *, in_place: bool = False) -> Any:
        """Global element-wise MAX reduction across all ranks on device or host buffers."""

        return self._communicator.allreduce_max_device(local_arrays, in_place=in_place)

    def to_dict(self) -> dict[str, object]:
        return {
            "config": self.config.to_dict(),
            "backend": self._communicator.backend_name,
            "z_splits": list(self._z_splits),
            "slabs": [s.to_dict() for s in self._slabs],
        }


# ---------------------------------------------------------------------------
# Distributed 2D / 3D Poisson Solver (Exact Axial Schur-Complement & Additive-Schwarz PCG)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DistributedPoissonResult:
    """Result of a distributed 2D cylindrical Poisson / Helmholtz solve."""

    local_phi_v: list[np.ndarray] | np.ndarray
    true_residual_l2: float
    rhs_l2: float
    iterations: int
    converged: bool
    method: str
    comm_bytes: int

    def assemble_global(self, decomp: AxialDomainDecomposition) -> np.ndarray:
        """Assemble the full ``(nr+1, nz+1)`` potential array (in-process multi-rank mode)."""

        if isinstance(self.local_phi_v, np.ndarray):
            if decomp.num_ranks == 1:
                return self.local_phi_v.copy()
            raise PIC2DValidationError(
                "assemble_global requires a list of per-rank local fields (use allgather in SPMD mode)"
            )
        return decomp.assemble_global_field(self.local_phi_v)


@dataclass(frozen=True, slots=True)
class DistributedAzimuthalPoissonResult3D:
    """Result of a distributed 3D azimuthal Fourier-mode Poisson solve."""

    local_phi_v: list[np.ndarray] | np.ndarray
    max_mode_residual_l2: float
    total_iterations: int
    converged: bool
    method: str
    comm_bytes: int

    def assemble_global(self, decomp: AxialDomainDecomposition) -> np.ndarray:
        if isinstance(self.local_phi_v, np.ndarray):
            if decomp.num_ranks == 1:
                return self.local_phi_v.copy()
            raise PIC2DValidationError(
                "assemble_global requires a list of per-rank local 3D fields"
            )
        return decomp.assemble_global_field(self.local_phi_v)


class DistributedPoissonSolver:
    """Distributed parallel 2D cylindrical Poisson / Helmholtz solver across axial slabs.

    Supports two mathematically rigorous domain-decomposition methods that achieve
    ``< 1e-12`` parity against the single-rank reference across 2/4/8+ ranks:

    * ``method="schur"`` (exact non-overlapping axial Schur-complement condensation):
      Every rank independently builds and LU-factors its own interior slab operator
      :math:`A_{I_r, I_r}` (zero communication), computes its local Schur contribution
      onto the :math:`P-1` axial separator planes :math:`\\Gamma = \\{j_1, \\dots, j_{P-1}\\}`,
      assembles the tiny :math:`O((P-1)(n_r+1))` interface Schur system via
      ``communicator.allreduce_sum``, and recovers exact interior potentials in parallel
      followed by one ``exchange_field_halos`` pass.
    * ``method="schwarz_pcg"`` (overlapping symmetric Additive-Schwarz PCG):
      Every iteration performs a halo-coupled distributed matvec (``exchange_field_halos``),
      an exact symmetric Additive-Schwarz preconditioner step
      :math:`M^{-1} = \\sum_r R_r^T A_{\\Omega_r}^{-1} R_r` (``exchange_field_halos`` ->
      parallel local subdomain solves -> ``fold_charge_halos``), and distributed
      global inner products via ``communicator.allreduce_sum``.
    """

    def __init__(
        self,
        masks: MeshMasks,
        decomp: AxialDomainDecomposition,
        *,
        method: Literal["schur", "schwarz_pcg"] = "schur",
        cond_r: np.ndarray | None = None,
        cond_z: np.ndarray | None = None,
        mass_node: np.ndarray | None = None,
        dirichlet_mask: np.ndarray | None = None,
        chi_node: np.ndarray | None = None,
        relative_tolerance: float = 1.0e-13,
        absolute_tolerance: float = 0.0,
        max_iterations: int = 500,
    ) -> None:
        if method not in ("schur", "schwarz_pcg"):
            raise PIC2DValidationError(f"method must be 'schur' or 'schwarz_pcg', got {method!r}")
        if masks.grid != decomp.grid:
            raise PIC2DValidationError("masks.grid must match decomp.grid")

        self.masks = masks
        self.decomp = decomp
        self.method: Literal["schur", "schwarz_pcg"] = method
        self.relative_tolerance = float(relative_tolerance)
        self.absolute_tolerance = float(absolute_tolerance)
        self.max_iterations = _integer("max_iterations", max_iterations, 1)

        if chi_node is not None:
            cr, cz, diag = modified_conductances(masks, chi_node)
        else:
            cr = masks.cond_r if cond_r is None else np.asarray(cond_r, dtype=np.float64)
            cz = masks.cond_z if cond_z is None else np.asarray(cond_z, dtype=np.float64)
            diag = np.zeros(masks.grid.node_shape, dtype=np.float64)
            diag[:-1, :] += cr
            diag[1:, :] += cr
            diag[:, :-1] += cz
            diag[:, 1:] += cz
        self.cond_r = cr
        self.cond_z = cz
        if mass_node is not None:
            m_arr = np.asarray(mass_node, dtype=np.float64)
            if m_arr.shape != masks.grid.node_shape:
                raise PIC2DValidationError(f"mass_node shape {m_arr.shape} != {masks.grid.node_shape}")
            self.mass_node: np.ndarray | None = m_arr
            self.diagonal = diag + m_arr
        else:
            self.mass_node = None
            self.diagonal = diag

        d_mask = masks.dirichlet_node if dirichlet_mask is None else np.asarray(dirichlet_mask, dtype=bool)
        if d_mask.shape != masks.grid.node_shape:
            raise PIC2DValidationError("dirichlet_mask shape mismatch")
        self.dirichlet_mask = d_mask
        active_node = masks.plasma_node | masks.dielectric_node if masks.has_dielectric else masks.plasma_node
        self.unknown = active_node & ~d_mask
        self.unknown_count = int(np.count_nonzero(self.unknown))

        # Precompute rank-local factorizations
        self._p = decomp.num_ranks
        self._spmd = decomp.communicator.is_spmd
        self._active_ranks = [decomp.communicator.rank] if self._spmd else list(range(self._p))

        # Schur data structures
        self._sep_cols: list[int] = list(decomp.z_splits[1:-1])
        self._sep_rows: list[np.ndarray] = [np.flatnonzero(self.unknown[:, j]) for j in self._sep_cols]
        self._sep_offsets: list[int] = [0]
        for rows in self._sep_rows:
            self._sep_offsets.append(self._sep_offsets[-1] + int(rows.size))
        self._n_gamma: int = self._sep_offsets[-1]

        self._interior_index: dict[int, np.ndarray] = {}
        self._interior_lu: dict[int, SuperLU | None] = {}
        self._interior_count: dict[int, int] = {}
        self._interior_couplings: dict[int, list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]] = {}
        self._schur_lu: tuple[np.ndarray, np.ndarray] | None = None

        # Overlapping Schwarz subdomain factorizations
        self._schwarz_index: dict[int, np.ndarray] = {}
        self._schwarz_lu: dict[int, SuperLU | None] = {}
        self._schwarz_count: dict[int, int] = {}

        if self.method == "schur":
            self._setup_schur()
        else:
            self._setup_schwarz()

    def _build_column_submatrix(self, col_start: int, col_end: int) -> tuple[np.ndarray, SuperLU | None, int]:
        """Build and LU-factor the SPD submatrix on global columns ``[col_start, col_end)``."""

        nr_nodes = self.masks.grid.radial_cells + 1
        n_cols = col_end - col_start
        if n_cols <= 0:
            return np.full((nr_nodes, 0), -1, dtype=np.int64), None, 0

        unk_sub = self.unknown[:, col_start:col_end]
        count = int(np.count_nonzero(unk_sub))
        index = np.full((nr_nodes, n_cols), -1, dtype=np.int64)
        if count == 0:
            return index, None, 0
        index[unk_sub] = np.arange(count, dtype=np.int64)

        rows_list: list[np.ndarray] = [np.arange(count, dtype=np.int64)]
        cols_list: list[np.ndarray] = [np.arange(count, dtype=np.int64)]
        vals_list: list[np.ndarray] = [self.diagonal[:, col_start:col_end][unk_sub]]

        # Radial edges inside [col_start, col_end)
        cr_sub = self.cond_r[:, col_start:col_end]
        a_r = index[:-1, :]
        b_r = index[1:, :]
        valid_r = (a_r >= 0) & (b_r >= 0) & (cr_sub != 0.0)
        if np.any(valid_r):
            ar = a_r[valid_r]
            br = b_r[valid_r]
            cv = -cr_sub[valid_r]
            rows_list.extend((ar, br))
            cols_list.extend((br, ar))
            vals_list.extend((cv, cv))

        # Axial edges strictly inside [col_start, col_end)
        if n_cols > 1:
            cz_sub = self.cond_z[:, col_start : col_end - 1]
            a_z = index[:, :-1]
            b_z = index[:, 1:]
            valid_z = (a_z >= 0) & (b_z >= 0) & (cz_sub != 0.0)
            if np.any(valid_z):
                az = a_z[valid_z]
                bz = b_z[valid_z]
                cv = -cz_sub[valid_z]
                rows_list.extend((az, bz))
                cols_list.extend((bz, az))
                vals_list.extend((cv, cv))

        mat = sparse.csc_matrix(
            (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
            shape=(count, count),
            dtype=np.float64,
        )
        return index, splu(mat), count

    def _setup_schur(self) -> None:
        splits = self.decomp.z_splits
        nz = self.masks.grid.axial_cells
        p = self._p
        n_gamma = self._n_gamma

        local_s_contribs: list[np.ndarray] = []
        for r in self._active_ranks:
            col_lo = 0 if r == 0 else splits[r] + 1
            col_hi = nz + 1 if r == p - 1 else splits[r + 1]
            idx_r, lu_r, cnt_r = self._build_column_submatrix(col_lo, col_hi)
            self._interior_index[r] = idx_r
            self._interior_lu[r] = lu_r
            self._interior_count[r] = cnt_r

            # Build couplings between interior I_r and adjacent separators (r-1 on left, r on right)
            couplings: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
            if cnt_r > 0 and n_gamma > 0:
                if r > 0:
                    k_left = r - 1
                    j_sep = self._sep_cols[k_left]
                    sep_rows = self._sep_rows[k_left]
                    sep_off = self._sep_offsets[k_left]
                    # Interior column immediately right of j_sep is local col 0 (global j_sep + 1)
                    i_indices: list[int] = []
                    g_indices: list[int] = []
                    c_vals: list[float] = []
                    for pos, i_node in enumerate(sep_rows):
                        int_id = int(idx_r[i_node, 0])
                        cz_val = float(self.cond_z[i_node, j_sep])
                        if int_id >= 0 and cz_val != 0.0:
                            i_indices.append(int_id)
                            g_indices.append(sep_off + pos)
                            c_vals.append(-cz_val)
                    if i_indices:
                        couplings.append(
                            (
                                k_left,
                                np.asarray(i_indices, dtype=np.int64),
                                np.asarray(g_indices, dtype=np.int64),
                                np.asarray(c_vals, dtype=np.float64),
                            )
                        )
                if r < p - 1:
                    k_right = r
                    j_sep = self._sep_cols[k_right]
                    sep_rows = self._sep_rows[k_right]
                    sep_off = self._sep_offsets[k_right]
                    # Interior column immediately left of j_sep is local col -1 (global j_sep - 1)
                    i_indices = []
                    g_indices = []
                    c_vals = []
                    for pos, i_node in enumerate(sep_rows):
                        int_id = int(idx_r[i_node, -1])
                        cz_val = float(self.cond_z[i_node, j_sep - 1])
                        if int_id >= 0 and cz_val != 0.0:
                            i_indices.append(int_id)
                            g_indices.append(sep_off + pos)
                            c_vals.append(-cz_val)
                    if i_indices:
                        couplings.append(
                            (
                                k_right,
                                np.asarray(i_indices, dtype=np.int64),
                                np.asarray(g_indices, dtype=np.int64),
                                np.asarray(c_vals, dtype=np.float64),
                            )
                        )
            self._interior_couplings[r] = couplings

            if n_gamma > 0:
                s_loc = np.zeros((n_gamma, n_gamma), dtype=np.float64)
                if lu_r is not None and couplings:
                    # Collect unique active separator columns coupled to rank r
                    active_g = np.unique(np.concatenate([c[2] for c in couplings]))
                    g_to_local = {int(g): idx for idx, g in enumerate(active_g)}
                    b_dense = np.zeros((cnt_r, active_g.size), dtype=np.float64)
                    for _, i_idx, g_idx, vals in couplings:
                        loc_cols = np.array([g_to_local[int(g)] for g in g_idx], dtype=np.int64)
                        b_dense[i_idx, loc_cols] += vals
                    w_dense = lu_r.solve(b_dense)
                    s_small = -(b_dense.T @ w_dense)
                    s_loc[np.ix_(active_g, active_g)] = s_small
                local_s_contribs.append(s_loc)

        if n_gamma > 0:
            # Build A_{Gamma, Gamma} (identical on all ranks from local grid/conductances)
            s_mat = np.zeros((n_gamma, n_gamma), dtype=np.float64)
            for k, j_sep in enumerate(self._sep_cols):
                rows = self._sep_rows[k]
                off = self._sep_offsets[k]
                pos_map = {int(i): off + idx for idx, i in enumerate(rows)}
                for idx, i_node in enumerate(rows):
                    g_i = off + idx
                    s_mat[g_i, g_i] = self.diagonal[i_node, j_sep]
                    if int(i_node) + 1 in pos_map:
                        c = float(self.cond_r[i_node, j_sep])
                        g_next = pos_map[int(i_node) + 1]
                        s_mat[g_i, g_next] -= c
                        s_mat[g_next, g_i] -= c
                # Direct coupling between adjacent separators when a 1-cell slab separates them
                if k + 1 < len(self._sep_cols) and self._sep_cols[k + 1] == j_sep + 1:
                    next_rows = self._sep_rows[k + 1]
                    next_off = self._sep_offsets[k + 1]
                    next_map = {int(i): next_off + idx for idx, i in enumerate(next_rows)}
                    for idx, i_node in enumerate(rows):
                        if int(i_node) in next_map:
                            c = float(self.cond_z[i_node, j_sep])
                            g_a = off + idx
                            g_b = next_map[int(i_node)]
                            s_mat[g_a, g_b] -= c
                            s_mat[g_b, g_a] -= c

            # Reduce local Schur contributions across ranks via communicator.allreduce_sum
            s_reduced = self.decomp.communicator.allreduce_sum(
                local_s_contribs[0] if self._spmd else local_s_contribs
            )
            s_mat = s_mat + s_reduced
            self._schur_lu = lu_factor(s_mat)

    def _setup_schwarz(self) -> None:
        for r in self._active_ranks:
            s = self.decomp.slab(r)
            idx_r, lu_r, cnt_r = self._build_column_submatrix(s.local_node_start, s.local_node_end)
            self._schwarz_index[r] = idx_r
            self._schwarz_lu[r] = lu_r
            self._schwarz_count[r] = cnt_r

    def _apply_local_operator_canonical(self, rank: int, phi_local_synced: np.ndarray) -> np.ndarray:
        """Apply ``A phi`` on rank ``rank``'s canonical columns using halo-synced ``phi_local_synced``."""

        s = self.decomp.slab(rank)
        nz = self.masks.grid.axial_cells
        out = np.zeros_like(phi_local_synced)
        c_start = s.left_halo
        c_end = c_start + s.canonical_node_count
        g_start = s.canonical_node_start
        g_end = s.canonical_node_end

        phi_can = phi_local_synced[:, c_start:c_end]
        # Radial fluxes within canonical columns
        radial = self.cond_r[:, g_start:g_end] * (phi_can[:-1, :] - phi_can[1:, :])
        out[:-1, c_start:c_end] += radial
        out[1:, c_start:c_end] -= radial

        # Left axial neighbor flux: edge (j-1, j) for j in [max(1, g_start), g_end)
        j_lo = max(1, g_start)
        if j_lo < g_end:
            loc_lo = j_lo - s.local_node_start
            loc_hi = g_end - s.local_node_start
            out[:, loc_lo:loc_hi] += self.cond_z[:, j_lo - 1 : g_end - 1] * (
                phi_local_synced[:, loc_lo:loc_hi] - phi_local_synced[:, loc_lo - 1 : loc_hi - 1]
            )

        # Right axial neighbor flux: edge (j, j+1) for j in [g_start, min(nz, g_end))
        j_hi = min(nz, g_end)
        if g_start < j_hi:
            loc_lo = g_start - s.local_node_start
            loc_hi = j_hi - s.local_node_start
            out[:, loc_lo:loc_hi] += self.cond_z[:, g_start:j_hi] * (
                phi_local_synced[:, loc_lo:loc_hi] - phi_local_synced[:, loc_lo + 1 : loc_hi + 1]
            )

        if self.mass_node is not None:
            out[:, c_start:c_end] += self.mass_node[:, g_start:g_end] * phi_can
        return out

    def _local_boundary_array(
        self,
        rank: int,
        potentials: BoundaryPotentials | None,
        boundary_phi_2d: np.ndarray | None,
    ) -> np.ndarray:
        s = self.decomp.slab(rank)
        if boundary_phi_2d is not None:
            if boundary_phi_2d.shape == self.masks.grid.node_shape:
                bc_loc = boundary_phi_2d[:, s.global_local_slice].copy()
            elif boundary_phi_2d.shape == (self.masks.grid.radial_cells + 1, s.local_node_count):
                bc_loc = boundary_phi_2d.copy()
            else:
                raise PIC2DValidationError("boundary_phi_2d has incompatible shape")
            bc_loc[~self.dirichlet_mask[:, s.global_local_slice]] = 0.0
            return bc_loc
        if potentials is None:
            return np.zeros((self.masks.grid.radial_cells + 1, s.local_node_count), dtype=np.float64)
        bc_global = boundary_potential_array(self.masks, potentials)
        bc_loc = bc_global[:, s.global_local_slice].copy()
        bc_loc[~self.dirichlet_mask[:, s.global_local_slice]] = 0.0
        return bc_loc

    def _compute_true_residual_l2(
        self,
        local_charges: list[np.ndarray],
        local_phis_synced: list[np.ndarray],
    ) -> float:
        sq_list: list[np.ndarray] = []
        for idx, r in enumerate(self._active_ranks):
            s = self.decomp.slab(r)
            can_sl = s.canonical_local_slice
            ap = self._apply_local_operator_canonical(r, local_phis_synced[idx])
            res = local_charges[idx][:, can_sl] - ap[:, can_sl]
            unk_can = self.unknown[:, s.global_canonical_slice]
            res_u = np.where(unk_can, res, 0.0)
            sq_list.append(np.array([float(np.sum(res_u * res_u))], dtype=np.float64))
        total_sq = float(
            self.decomp.communicator.allreduce_sum(sq_list[0] if self._spmd else sq_list)[0]
        )
        return sqrt(max(0.0, total_sq))

    def solve(
        self,
        local_charges: Sequence[np.ndarray] | np.ndarray,
        potentials: BoundaryPotentials | None = None,
        *,
        boundary_phi_2d: np.ndarray | Sequence[np.ndarray] | None = None,
    ) -> DistributedPoissonResult:
        """Solve the distributed 2D Poisson / Helmholtz system across all ranks.

        Accepts either:
        * a sequence of ``num_ranks`` local charge arrays ``(nr+1, local_nz_r)``
          (in-process multi-rank mode), or
        * a single rank's local charge array ``(nr+1, local_nz_r)`` (SPMD mode on
          :class:`NCCLCommunicator` or ``num_ranks == 1``).
        """

        bytes_before = int(getattr(self.decomp.communicator, "bytes_transferred", 0))
        spmd_input = isinstance(local_charges, np.ndarray)
        if spmd_input:
            if not self._spmd and self._p != 1:
                raise PIC2DValidationError(
                    f"single array passed to DistributedPoissonSolver with local num_ranks={self._p}"
                )
            charges_work = [np.ascontiguousarray(local_charges, dtype=np.float64)]
        else:
            if len(local_charges) != self._p:
                raise PIC2DValidationError(
                    f"local_charges must have length {self._p}, got {len(local_charges)}"
                )
            charges_work = [np.ascontiguousarray(a, dtype=np.float64) for a in local_charges]

        # Build local boundary arrays (with halos) and local RHS on canonical unknowns
        bc_locals: list[np.ndarray] = []
        rhs_locals: list[np.ndarray] = []
        rhs_sq_list: list[np.ndarray] = []
        for idx, r in enumerate(self._active_ranks):
            s = self.decomp.slab(r)
            if isinstance(boundary_phi_2d, Sequence) and not isinstance(boundary_phi_2d, np.ndarray):
                bc_arg = boundary_phi_2d[idx]
            else:
                bc_arg = boundary_phi_2d
            bc_loc = self._local_boundary_array(r, potentials, bc_arg)
            bc_locals.append(bc_loc)
            ap_bc = self._apply_local_operator_canonical(r, bc_loc)
            rhs_loc = np.zeros_like(bc_loc)
            can_sl = s.canonical_local_slice
            unk_can = self.unknown[:, s.global_canonical_slice]
            rhs_can = np.where(unk_can, charges_work[idx][:, can_sl] - ap_bc[:, can_sl], 0.0)
            rhs_loc[:, can_sl] = rhs_can
            rhs_locals.append(rhs_loc)
            rhs_sq_list.append(np.array([float(np.sum(rhs_can * rhs_can))], dtype=np.float64))

        rhs_l2 = sqrt(
            max(
                0.0,
                float(
                    self.decomp.communicator.allreduce_sum(
                        rhs_sq_list[0] if self._spmd else rhs_sq_list
                    )[0]
                ),
            )
        )
        tol = max(self.absolute_tolerance, self.relative_tolerance * rhs_l2)

        if self.unknown_count == 0 or rhs_l2 == 0.0:
            if self._spmd:
                synced_zero: Any = self.decomp.exchange_field_halos_device(bc_locals[0])
            else:
                synced_zero_list = self.decomp.exchange_field_halos(bc_locals)
                synced_zero = synced_zero_list[0] if spmd_input else synced_zero_list
            bytes_after = int(getattr(self.decomp.communicator, "bytes_transferred", 0))
            return DistributedPoissonResult(
                local_phi_v=synced_zero,
                true_residual_l2=0.0,
                rhs_l2=rhs_l2,
                iterations=0,
                converged=True,
                method=self.method,
                comm_bytes=bytes_after - bytes_before,
            )

        if self.method == "schur":
            local_phis_synced, iterations = self._solve_schur_impl(bc_locals, rhs_locals)
        else:
            local_phis_synced, iterations = self._solve_schwarz_pcg_impl(bc_locals, rhs_locals, tol)

        true_res = self._compute_true_residual_l2(charges_work, local_phis_synced)
        converged = isfinite(true_res) and (true_res <= tol or true_res <= 1.0e-14 * max(1.0, rhs_l2))
        bytes_after = int(getattr(self.decomp.communicator, "bytes_transferred", 0))
        if not converged:
            raise PIC2DConvergenceError(
                f"DistributedPoissonSolver({self.method}) failed residual contract: "
                f"true_res={true_res:.3e} > tol={tol:.3e} (rhs_l2={rhs_l2:.3e}, iters={iterations})"
            )
        return DistributedPoissonResult(
            local_phi_v=local_phis_synced[0] if spmd_input else local_phis_synced,
            true_residual_l2=true_res,
            rhs_l2=rhs_l2,
            iterations=iterations,
            converged=True,
            method=self.method,
            comm_bytes=bytes_after - bytes_before,
        )

    def _solve_schur_impl(
        self,
        bc_locals: list[np.ndarray],
        rhs_locals: list[np.ndarray],
    ) -> tuple[list[np.ndarray], int]:
        splits = self.decomp.z_splits
        nz = self.masks.grid.axial_cells
        p = self._p
        n_gamma = self._n_gamma

        # Step 1: Parallel independent interior solves y_r = A_{I_r, I_r}^{-1} f_{I_r}
        f_int_by_idx: list[np.ndarray] = []
        g_contribs: list[np.ndarray] = []
        for idx, r in enumerate(self._active_ranks):
            s = self.decomp.slab(r)
            col_lo = 0 if r == 0 else splits[r] + 1
            col_hi = nz + 1 if r == p - 1 else splits[r + 1]
            cnt_r = self._interior_count[r]
            lu_r = self._interior_lu[r]
            g_loc = np.zeros(n_gamma, dtype=np.float64)

            # Rank r >= 1 canonically owns separator column j_r = splits[r]
            if r > 0 and n_gamma > 0:
                k_own = r - 1
                j_sep = self._sep_cols[k_own]
                j_sep_loc = j_sep - s.local_node_start
                rows = self._sep_rows[k_own]
                off = self._sep_offsets[k_own]
                if rows.size > 0:
                    g_loc[off : off + rows.size] += rhs_locals[idx][rows, j_sep_loc]

            if cnt_r > 0 and lu_r is not None:
                loc_lo = col_lo - s.local_node_start
                loc_hi = col_hi - s.local_node_start
                unk_int = self.unknown[:, col_lo:col_hi]
                f_int = rhs_locals[idx][:, loc_lo:loc_hi][unk_int].copy()
                f_int_by_idx.append(f_int)
                y_r = lu_r.solve(f_int)
                for _, i_idx, g_idx, vals in self._interior_couplings[r]:
                    np.add.at(g_loc, g_idx, -(vals * y_r[i_idx]))
            else:
                f_int_by_idx.append(np.empty(0, dtype=np.float64))
            g_contribs.append(g_loc)

        # Step 2: Reduce interface RHS and solve compact Schur complement system
        if n_gamma > 0:
            assert self._schur_lu is not None
            g_gamma = self.decomp.communicator.allreduce_sum(
                g_contribs[0] if self._spmd else g_contribs
            )
            u_gamma = lu_solve(self._schur_lu, g_gamma)
        else:
            u_gamma = np.empty(0, dtype=np.float64)

        # Step 3: Parallel exact interior recovery u_{I_r} = A_{I_r, I_r}^{-1} (f_{I_r} - B_r u_Gamma)
        phi_locals: list[np.ndarray] = []
        for idx, r in enumerate(self._active_ranks):
            s = self.decomp.slab(r)
            col_lo = 0 if r == 0 else splits[r] + 1
            col_hi = nz + 1 if r == p - 1 else splits[r + 1]
            phi_r = bc_locals[idx].copy()

            if r > 0 and n_gamma > 0:
                k_own = r - 1
                j_sep = self._sep_cols[k_own]
                j_sep_loc = j_sep - s.local_node_start
                rows = self._sep_rows[k_own]
                off = self._sep_offsets[k_own]
                if rows.size > 0:
                    phi_r[rows, j_sep_loc] = u_gamma[off : off + rows.size]

            lu_r = self._interior_lu[r]
            if self._interior_count[r] > 0 and lu_r is not None:
                rhs_corr = f_int_by_idx[idx].copy()
                for _, i_idx, g_idx, vals in self._interior_couplings[r]:
                    np.add.at(rhs_corr, i_idx, -(vals * u_gamma[g_idx]))
                u_int = lu_r.solve(rhs_corr)
                loc_lo = col_lo - s.local_node_start
                loc_hi = col_hi - s.local_node_start
                unk_int = self.unknown[:, col_lo:col_hi]
                sub_view = phi_r[:, loc_lo:loc_hi]
                sub_view[unk_int] = u_int
            phi_locals.append(phi_r)

        # Step 4: One halo exchange to populate ghost cells on all ranks
        if self._spmd:
            synced = [self.decomp.exchange_field_halos_device(phi_locals[0])]
        else:
            synced = self.decomp.exchange_field_halos(phi_locals)
        return synced, 1

    def _apply_schwarz_precond(self, r_locals: list[np.ndarray]) -> list[np.ndarray]:
        """Apply symmetric Additive-Schwarz preconditioner ``M^{-1} = sum_r R_r^T A_r^{-1} R_r``."""

        if self._spmd:
            r_synced = [self.decomp.exchange_field_halos_device(r_locals[0])]
        else:
            r_synced = self.decomp.exchange_field_halos(r_locals)

        y_locals: list[np.ndarray] = []
        for idx, r in enumerate(self._active_ranks):
            s = self.decomp.slab(r)
            y_r = np.zeros_like(r_synced[idx])
            lu_r = self._schwarz_lu[r]
            if lu_r is not None and self._schwarz_count[r] > 0:
                unk_loc = self.unknown[:, s.global_local_slice]
                y_r[unk_loc] = lu_r.solve(r_synced[idx][unk_loc])
            y_locals.append(y_r)

        if self._spmd:
            z_locals = [self.decomp.fold_charge_halos_device(y_locals[0], sync_halos=False)]
        else:
            z_locals = self.decomp.fold_charge_halos(y_locals, sync_halos=False)

        # Keep non-canonical halo entries zeroed for exact canonical dot products
        for idx, r in enumerate(self._active_ranks):
            s = self.decomp.slab(r)
            c_start = s.left_halo
            c_end = c_start + s.canonical_node_count
            if c_start > 0:
                z_locals[idx][:, :c_start] = 0.0
            if c_end < z_locals[idx].shape[1]:
                z_locals[idx][:, c_end:] = 0.0
            unk_can = self.unknown[:, s.global_canonical_slice]
            z_locals[idx][:, c_start:c_end] = np.where(unk_can, z_locals[idx][:, c_start:c_end], 0.0)
        return z_locals

    def _distributed_matvec(self, p_locals: list[np.ndarray]) -> list[np.ndarray]:
        if self._spmd:
            p_synced = [self.decomp.exchange_field_halos_device(p_locals[0])]
        else:
            p_synced = self.decomp.exchange_field_halos(p_locals)
        q_locals: list[np.ndarray] = []
        for idx, r in enumerate(self._active_ranks):
            s = self.decomp.slab(r)
            q_r = self._apply_local_operator_canonical(r, p_synced[idx])
            can_sl = s.canonical_local_slice
            unk_can = self.unknown[:, s.global_canonical_slice]
            q_r[:, can_sl] = np.where(unk_can, q_r[:, can_sl], 0.0)
            q_locals.append(q_r)
        return q_locals

    def _distributed_dot(self, a_locals: list[np.ndarray], b_locals: list[np.ndarray]) -> float:
        dots: list[np.ndarray] = []
        for idx, r in enumerate(self._active_ranks):
            can_sl = self.decomp.slab(r).canonical_local_slice
            dots.append(
                np.array(
                    [float(np.sum(a_locals[idx][:, can_sl] * b_locals[idx][:, can_sl]))],
                    dtype=np.float64,
                )
            )
        return float(
            self.decomp.communicator.allreduce_sum(dots[0] if self._spmd else dots)[0]
        )

    def _solve_schwarz_pcg_impl(
        self,
        bc_locals: list[np.ndarray],
        rhs_locals: list[np.ndarray],
        tol: float,
    ) -> tuple[list[np.ndarray], int]:
        x_locals = [np.zeros_like(rhs) for rhs in rhs_locals]
        r_locals = [rhs.copy() for rhs in rhs_locals]
        z_locals = self._apply_schwarz_precond(r_locals)
        p_locals = [z.copy() for z in z_locals]
        rho = self._distributed_dot(r_locals, z_locals)
        iterations = 0

        for _ in range(self.max_iterations):
            res_norm = sqrt(max(0.0, self._distributed_dot(r_locals, r_locals)))
            if res_norm <= tol:
                break
            iterations += 1
            q_locals = self._distributed_matvec(p_locals)
            denom = self._distributed_dot(p_locals, q_locals)
            if not isfinite(denom) or denom <= 0.0:
                raise PIC2DConvergenceError("Additive-Schwarz PCG lost positive definiteness")
            alpha = rho / denom
            for idx in range(len(self._active_ranks)):
                x_locals[idx] = x_locals[idx] + alpha * p_locals[idx]
                r_locals[idx] = r_locals[idx] - alpha * q_locals[idx]
            res_norm = sqrt(max(0.0, self._distributed_dot(r_locals, r_locals)))
            if res_norm <= tol:
                break
            z_locals = self._apply_schwarz_precond(r_locals)
            rho_new = self._distributed_dot(r_locals, z_locals)
            if rho == 0.0:
                break
            beta = rho_new / rho
            for idx in range(len(self._active_ranks)):
                p_locals[idx] = z_locals[idx] + beta * p_locals[idx]
            rho = rho_new

        phi_locals: list[np.ndarray] = []
        for idx, r in enumerate(self._active_ranks):
            s = self.decomp.slab(r)
            phi_r = bc_locals[idx].copy()
            can_sl = s.canonical_local_slice
            unk_can = self.unknown[:, s.global_canonical_slice]
            phi_r[:, can_sl] = np.where(unk_can, x_locals[idx][:, can_sl], phi_r[:, can_sl])
            phi_locals.append(phi_r)

        if self._spmd:
            synced = [self.decomp.exchange_field_halos_device(phi_locals[0])]
        else:
            synced = self.decomp.exchange_field_halos(phi_locals)
        return synced, iterations


class DistributedAzimuthalPoisson3D:
    """Distributed parallel 3D cylindrical azimuthal Fourier-mode Poisson solver.

    Because the azimuthal Fourier transform along ``theta`` is strictly local in
    ``z``, every rank transforms its own ``(nr+1, local_nz, n_theta)`` slab with
    zero communication, then solves each decoupled Helmholtz mode ``m = 0..M`` in
    parallel across ranks via :class:`DistributedPoissonSolver` (``"schur"`` or
    ``"schwarz_pcg"``), achieving ``< 1e-12`` parity against single-rank
    :class:`~cft_revival.pic2d.azimuthal_3d.AzimuthalPoisson3D`.
    """

    def __init__(
        self,
        masks: MeshMasks,
        azimuthal_config: AzimuthalModeConfig,
        decomp: AxialDomainDecomposition,
        *,
        method: Literal["schur", "schwarz_pcg"] = "schur",
        dirichlet_mask: np.ndarray | None = None,
        relative_tolerance: float = 1.0e-12,
        max_iterations: int = 500,
    ) -> None:
        self.masks = masks
        self.config = azimuthal_config
        self.decomp = decomp
        self.method = method
        self.active_max_mode = azimuthal_config.active_max_mode
        self._d_mask = (
            masks.dirichlet_node.copy()
            if dirichlet_mask is None
            else np.asarray(dirichlet_mask, dtype=bool).copy()
        )
        self._eps_vol = _permittivity_weighted_volume(masks)
        self._plasma_geom_vol = np.where(masks.plasma_node, masks.geometric_volume_m3, 0.0)

        self._mode_solvers: list[DistributedPoissonSolver] = []
        for m in range(self.active_max_mode + 1):
            mass_m = _mode_mass_array(masks, self._eps_vol, m, azimuthal_config.sector_fraction)
            d_m = self._d_mask if m == 0 else (self._d_mask | masks.axis_node)
            self._mode_solvers.append(
                DistributedPoissonSolver(
                    masks,
                    decomp,
                    method=method,
                    mass_node=mass_m if m > 0 else None,
                    dirichlet_mask=d_m,
                    relative_tolerance=relative_tolerance,
                    max_iterations=max_iterations,
                )
            )

    def solve(
        self,
        local_rho_3d: Sequence[np.ndarray] | np.ndarray,
        potentials: BoundaryPotentials | None = None,
        *,
        boundary_phi_3d: np.ndarray | None = None,
    ) -> DistributedAzimuthalPoissonResult3D:
        """Solve 3D Poisson on distributed ``(nr+1, local_nz_r, n_theta)`` charge density slabs."""

        bytes_before = int(getattr(self.decomp.communicator, "bytes_transferred", 0))
        spmd_input = isinstance(local_rho_3d, np.ndarray)
        spmd = self.decomp.communicator.is_spmd
        active_ranks = [self.decomp.communicator.rank] if spmd else list(range(self.decomp.num_ranks))
        n_theta = self.config.n_theta
        n_bins = n_theta // 2 + 1
        nyquist_bin = n_theta // 2 if (n_theta % 2 == 0) else -1

        rho_list = [np.asarray(local_rho_3d, dtype=np.float64)] if spmd_input else [
            np.asarray(a, dtype=np.float64) for a in local_rho_3d
        ]

        # Local azimuthal rfft on each rank's slab (zero communication!)
        src_modes_list: list[np.ndarray] = []
        for idx, r in enumerate(active_ranks):
            s = self.decomp.slab(r)
            vol_loc = self._plasma_geom_vol[:, s.global_local_slice, None]
            src_modes_list.append(np.fft.rfft(rho_list[idx], axis=-1) * vol_loc)

        # Boundary mode arrays (global -> local slice)
        bc_modes_global: np.ndarray | None = None
        if boundary_phi_3d is not None:
            bc_modes_global = np.fft.rfft(np.asarray(boundary_phi_3d, dtype=np.float64), axis=-1)
        elif potentials is not None:
            bc_modes_global = np.zeros((*self.masks.grid.node_shape, n_bins), dtype=np.complex128)
            bc_2d = boundary_potential_array(self.masks, potentials)
            bc_modes_global[:, :, 0] = np.where(self._d_mask, float(n_theta) * bc_2d, 0.0)

        phi_modes_list = [
            np.zeros((*rho_list[idx].shape[:2], n_bins), dtype=np.complex128)
            for idx in range(len(active_ranks))
        ]
        max_rel_res = 0.0
        total_iters = 0

        for m in range(self.active_max_mode + 1):
            solver_m = self._mode_solvers[m]
            bc_re = None if bc_modes_global is None else np.ascontiguousarray(bc_modes_global[:, :, m].real)
            rhs_re = [np.ascontiguousarray(sm[:, :, m].real) for sm in src_modes_list]
            res_re = solver_m.solve(rhs_re[0] if spmd_input else rhs_re, boundary_phi_2d=bc_re)
            total_iters += res_re.iterations
            if res_re.rhs_l2 > 0.0:
                max_rel_res = max(max_rel_res, res_re.true_residual_l2 / res_re.rhs_l2)
            re_sols = [res_re.local_phi_v] if spmd_input else res_re.local_phi_v
            assert isinstance(re_sols, list)

            if m == 0 or m == nyquist_bin:
                for idx in range(len(active_ranks)):
                    phi_modes_list[idx][:, :, m] = re_sols[idx]
            else:
                bc_im = None if bc_modes_global is None else np.ascontiguousarray(bc_modes_global[:, :, m].imag)
                rhs_im = [np.ascontiguousarray(sm[:, :, m].imag) for sm in src_modes_list]
                res_im = solver_m.solve(rhs_im[0] if spmd_input else rhs_im, boundary_phi_2d=bc_im)
                total_iters += res_im.iterations
                if res_im.rhs_l2 > 0.0:
                    max_rel_res = max(max_rel_res, res_im.true_residual_l2 / res_im.rhs_l2)
                im_sols = [res_im.local_phi_v] if spmd_input else res_im.local_phi_v
                assert isinstance(im_sols, list)
                for idx in range(len(active_ranks)):
                    phi_modes_list[idx][:, :, m] = re_sols[idx] + 1j * im_sols[idx]

        # Local inverse azimuthal FFT on each rank's slab (zero communication!)
        phi_3d_list = [
            np.ascontiguousarray(np.fft.irfft(pm, n=n_theta, axis=-1), dtype=np.float64)
            for pm in phi_modes_list
        ]
        if spmd:
            synced_out: Any = self.decomp.exchange_field_halos_device(phi_3d_list[0])
        else:
            synced_list = self.decomp.exchange_field_halos(phi_3d_list)
            synced_out = synced_list[0] if spmd_input else synced_list
        bytes_after = int(getattr(self.decomp.communicator, "bytes_transferred", 0))
        return DistributedAzimuthalPoissonResult3D(
            local_phi_v=synced_out,
            max_mode_residual_l2=max_rel_res,
            total_iterations=total_iters,
            converged=True,
            method=self.method,
            comm_bytes=bytes_after - bytes_before,
        )


# ---------------------------------------------------------------------------
# Multi-GPU Weak / Strong Scaling Microbenchmark Helper (GCP 4x/8x H100 ready)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ScalingBenchmarkResult:
    """Timing and bandwidth metrics for one multi-rank scaling benchmark point."""

    backend: str
    mode: Literal["strong", "weak"]
    num_ranks: int
    nr: int
    nz: int
    total_particles: int
    iterations: int
    halo_ms_per_iter: float
    migration_ms_per_iter: float
    allreduce_ms_per_iter: float
    poisson_ms_per_iter: float
    halo_bandwidth_gb_s: float
    particles_migrated_per_s: float
    bytes_transferred: int

    def to_dict(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "mode": self.mode,
            "num_ranks": self.num_ranks,
            "nr": self.nr,
            "nz": self.nz,
            "total_particles": self.total_particles,
            "iterations": self.iterations,
            "halo_ms_per_iter": self.halo_ms_per_iter,
            "migration_ms_per_iter": self.migration_ms_per_iter,
            "allreduce_ms_per_iter": self.allreduce_ms_per_iter,
            "poisson_ms_per_iter": self.poisson_ms_per_iter,
            "halo_bandwidth_gb_s": self.halo_bandwidth_gb_s,
            "particles_migrated_per_s": self.particles_migrated_per_s,
            "bytes_transferred": self.bytes_transferred,
        }


def run_multigpu_scaling_benchmark(
    *,
    num_ranks: int | None = None,
    backend: Literal["auto", "nccl", "gloo", "local", "torch_nccl", "torch_gloo", "cupy_nccl"] = "auto",
    mode: Literal["strong", "weak"] = "strong",
    nr: int = 32,
    nz: int = 128,
    particles_per_rank_or_total: int = 40_000,
    iterations: int = 10,
    use_warp_cuda: bool = False,
    poisson_method: Literal["schur", "schwarz_pcg"] = "schur",
    init_process_group: bool = False,
    seed: int = 1234,
) -> ScalingBenchmarkResult:
    """Run a self-contained weak/strong scaling microbenchmark for Open-CFT domain decomp.

    Measures:
    1. Nearest-neighbor 2D field halo exchange (``exchange_field_halos_device``)
    2. Two-phase cross-rank particle migration (``exchange_particles_device``)
    3. Global ``allreduce_sum_device`` + ``allreduce_max_device`` (ECsim-MG dot/CFL)
    4. Distributed 2D Poisson solve (:class:`DistributedPoissonSolver`)

    Launch on a GCP 4x H100 node via::

        torchrun --nproc_per_node=4 -m cft_revival.pic2d.domain_decomp \\
            --mode weak --nr 64 --nz 256 --particles 200000 --iters 25
    """

    from .mesh import build_mesh_masks
    from .models import ChannelGeometry

    comm = create_communicator(
        backend,
        world_size=num_ranks,
        init_process_group=init_process_group,
    )
    p = comm.num_ranks
    eff_nz = nz * p if mode == "weak" else nz
    eff_total_particles = (
        particles_per_rank_or_total * p if mode == "weak" else particles_per_rank_or_total
    )

    geom = (
        ChannelGeometry(2.0e-3, 0.0, 24.0e-3, 18.0e-3, 3.0e-3)
        if (nr % 3 == 0)
        else ChannelGeometry(2.0e-3, 0.0, 24.0e-3, 24.0e-3, 2.0e-3)
    )
    grid = Grid2D(geom, nr, eff_nz)
    masks = build_mesh_masks(grid)
    decomp = AxialDomainDecomposition(grid, DomainDecompConfig(num_ranks=p, halo_cells=2), communicator=comm)
    solver = DistributedPoissonSolver(masks, decomp, method=poisson_method, relative_tolerance=1.0e-12)

    rng = np.random.default_rng(seed + (comm.rank if comm.is_spmd else 0))
    use_wp = bool(use_warp_cuda and find_spec("warp") is not None)
    wp_mod: Any = None
    wp_dev = "cpu"
    if use_wp:
        import warp as wp  # type: ignore[import-not-found]

        if wp.is_cuda_available():
            wp_mod = wp
            n_gpus = max(1, int(wp.get_cuda_device_count()))
            wp_dev = f"cuda:{comm.rank % n_gpus}"
        else:
            use_wp = False

    # Prepare field buffers
    if comm.is_spmd:
        s = decomp.slab(comm.rank)
        f_np = rng.standard_normal((nr + 1, s.local_node_count))
        field_buf: Any = wp_mod.array(f_np, dtype=wp_mod.float64, device=wp_dev) if use_wp else f_np
        dot_np = np.array([1.25 + comm.rank, 2.5 + comm.rank], dtype=np.float64)
        dot_buf: Any = wp_mod.array(dot_np, dtype=wp_mod.float64, device=wp_dev) if use_wp else dot_np
        n_loc = max(1, eff_total_particles // p)
        z_loc = rng.uniform(s.z_min_m, s.z_max_m, size=n_loc)
        # Perturb ~5% of particles across adjacent rank boundaries
        z_shift = z_loc + rng.normal(0.0, 0.05 * (s.z_max_m - s.z_min_m), size=n_loc)
        z_shift = np.clip(z_shift, geom.z_min_m, geom.z_max_m)
        part_buf: Any = ParticleArrays(
            rng.uniform(0.0, geom.bore_radius_m, size=n_loc),
            z_shift,
            rng.standard_normal(n_loc) * 1.0e4,
            rng.standard_normal(n_loc) * 1.0e4,
            rng.standard_normal(n_loc) * 1.0e4,
        )
        q_loc: Any = np.where(
            masks.plasma_node[:, s.global_local_slice],
            1.0e-12 * rng.standard_normal((nr + 1, s.local_node_count)),
            0.0,
        )
    else:
        field_np_list = [rng.standard_normal((nr + 1, decomp.slab(r).local_node_count)) for r in range(p)]
        field_buf = (
            [wp_mod.array(a, dtype=wp_mod.float64, device=wp_dev) for a in field_np_list]
            if use_wp
            else field_np_list
        )
        dot_np_list = [np.array([1.25 + r, 2.5 + r], dtype=np.float64) for r in range(p)]
        dot_buf = (
            [wp_mod.array(a, dtype=wp_mod.float64, device=wp_dev) for a in dot_np_list]
            if use_wp
            else dot_np_list
        )
        part_list: list[ParticleArrays] = []
        base_n = max(1, eff_total_particles // p)
        for r in range(p):
            s = decomp.slab(r)
            z_loc = rng.uniform(s.z_min_m, s.z_max_m, size=base_n)
            z_shift = np.clip(
                z_loc + rng.normal(0.0, 0.05 * (s.z_max_m - s.z_min_m), size=base_n),
                geom.z_min_m,
                geom.z_max_m,
            )
            part_list.append(
                ParticleArrays(
                    rng.uniform(0.0, geom.bore_radius_m, size=base_n),
                    z_shift,
                    rng.standard_normal(base_n) * 1.0e4,
                    rng.standard_normal(base_n) * 1.0e4,
                    rng.standard_normal(base_n) * 1.0e4,
                )
            )
        part_buf = part_list
        q_loc = [
            np.where(
                masks.plasma_node[:, decomp.slab(r).global_local_slice],
                1.0e-12 * rng.standard_normal((nr + 1, decomp.slab(r).local_node_count)),
                0.0,
            )
            for r in range(p)
        ]

    potentials = BoundaryPotentials(300.0, 0.0)

    def _sync() -> None:
        if use_wp and wp_mod is not None:
            wp_mod.synchronize()
        if comm.is_spmd:
            comm.barrier()

    # Warmup
    decomp.exchange_field_halos_device(field_buf)
    decomp.allreduce_sum_device(dot_buf)
    solver.solve(q_loc, potentials)
    _sync()

    bytes_start = int(getattr(comm, "bytes_transferred", 0))

    # 1. Halo exchange benchmark
    halo_bytes_0 = int(getattr(comm, "bytes_transferred", 0))
    t0 = time.perf_counter()
    for _ in range(iterations):
        decomp.exchange_field_halos_device(field_buf, in_place=True)
    _sync()
    t_halo = max(1.0e-9, time.perf_counter() - t0)
    halo_bytes = int(getattr(comm, "bytes_transferred", 0)) - halo_bytes_0

    # 2. Particle migration benchmark
    t0 = time.perf_counter()
    migrated_total = 0
    for _ in range(iterations):
        res_mig = decomp.exchange_particles_device(part_buf)
        migrated_total += int(res_mig.migrated_count)
    _sync()
    t_mig = max(1.0e-9, time.perf_counter() - t0)

    # 3. Allreduce benchmark
    t0 = time.perf_counter()
    for _ in range(iterations):
        decomp.allreduce_sum_device(dot_buf)
        decomp.allreduce_max_device(dot_buf)
    _sync()
    t_allreduce = max(1.0e-9, time.perf_counter() - t0)

    # 4. Distributed Poisson benchmark
    t0 = time.perf_counter()
    for _ in range(iterations):
        solver.solve(q_loc, potentials)
    _sync()
    t_poisson = max(1.0e-9, time.perf_counter() - t0)

    total_bytes = int(getattr(comm, "bytes_transferred", 0)) - bytes_start
    return ScalingBenchmarkResult(
        backend=comm.backend_name,
        mode=mode,
        num_ranks=p,
        nr=nr,
        nz=eff_nz,
        total_particles=eff_total_particles,
        iterations=iterations,
        halo_ms_per_iter=(t_halo / iterations) * 1.0e3,
        migration_ms_per_iter=(t_mig / iterations) * 1.0e3,
        allreduce_ms_per_iter=(t_allreduce / iterations) * 1.0e3,
        poisson_ms_per_iter=(t_poisson / iterations) * 1.0e3,
        halo_bandwidth_gb_s=(halo_bytes / t_halo) / 1.0e9,
        particles_migrated_per_s=migrated_total / t_mig,
        bytes_transferred=total_bytes,
    )


__all__ = [
    "AxialDomainDecomposition",
    "CommunicatorBackend",
    "DeviceMigrationResult",
    "DistributedAzimuthalPoisson3D",
    "DistributedAzimuthalPoissonResult3D",
    "DistributedPoissonResult",
    "DistributedPoissonSolver",
    "DomainDecompConfig",
    "LocalInMemoryCommunicator",
    "MigrationResult",
    "NCCLCommunicator",
    "NCCLCommunicatorStub",
    "RebalanceResult",
    "ScalingBenchmarkResult",
    "SubdomainSlab",
    "compute_balanced_splits",
    "create_communicator",
    "discover_comm_backends",
    "load_imbalance",
    "run_multigpu_scaling_benchmark",
]


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint for GCP 4x/8x H100 torchrun
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Open-CFT multi-GPU NCCL domain decomposition scaling microbenchmark"
    )
    parser.add_argument("--backend", default="auto", choices=["auto", "nccl", "gloo", "local", "cupy_nccl"])
    parser.add_argument("--mode", default="strong", choices=["strong", "weak"])
    parser.add_argument("--ranks", type=int, default=None, help="Rank count (local mode) or WORLD_SIZE")
    parser.add_argument("--nr", type=int, default=32)
    parser.add_argument("--nz", type=int, default=128)
    parser.add_argument("--particles", type=int, default=40_000)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--poisson-method", default="schur", choices=["schur", "schwarz_pcg"])
    parser.add_argument("--warp-cuda", action="store_true")
    parser.add_argument("--init-pg", action="store_true", help="Initialize torch.distributed process group")
    args = parser.parse_args()

    res = run_multigpu_scaling_benchmark(
        num_ranks=args.ranks,
        backend=args.backend,
        mode=args.mode,
        nr=args.nr,
        nz=args.nz,
        particles_per_rank_or_total=args.particles,
        iterations=args.iters,
        use_warp_cuda=args.warp_cuda,
        poisson_method=args.poisson_method,
        init_process_group=args.init_pg or (int(os.environ.get("WORLD_SIZE", "1")) > 1),
    )
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps(res.to_dict(), indent=2))
