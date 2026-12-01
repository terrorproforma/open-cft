"""1D axial (``z``) slab domain decomposition and multi-GPU transport primitives.

Provides exact, conservative domain decomposition along the axial coordinate
``z`` for multi-GPU / NCCL scaling of Open-CFT PIC2D and 3D azimuthal PIC:

* :class:`DomainDecompConfig`: frozen, validated configuration dataclass with
  ``to_dict`` / ``from_dict`` serialization.
* :class:`CommunicatorBackend`: clean transport abstraction with:

  - :class:`LocalInMemoryCommunicator`: deterministic single-process multi-rank
    transport backend with explicit copy semantics and transfer telemetry.
  - :class:`NCCLCommunicatorStub`: fail-closed PyTorch-dist / CuPy-NCCL adapter
    contract for multi-GPU H100/B200 clusters.

* :class:`AxialDomainDecomposition`: partitions the ``nz`` axial cells into
  ``num_ranks`` contiguous non-empty slabs defined by integer split planes
  ``z_splits = (0, j_1, ..., j_{P-1}, nz)``, with:

  - exact canonical node ownership (every global node ``j in 0..nz`` has a
    unique owner rank; zero double-counting, zero gaps);
  - nearest-neighbor ghost-cell field synchronization (``exchange_field_halos``)
    for both 2D ``(nr+1, local_nz)`` and 3D ``(nr+1, local_nz, n_theta)`` arrays;
  - exact additive charge-halo folding (``fold_charge_halos``) matching
    single-rank global deposition to machine precision;
  - exact particle migration router (``migrate_particles``) conserving total
    particle count and coordinates bit-for-bit across arbitrary rank jumps;
  - dynamic histogram-based load balancing (``rebalance_splits`` /
    ``rebalance_and_migrate``) minimizing maximum per-rank particle load.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from math import isfinite
from numbers import Real
from typing import Literal

import numpy as np

from .azimuthal_3d import FIXED_POINT_SCALE as FIXED_POINT_SCALE_3D
from .azimuthal_3d import _trilinear_indices_and_weights
from .kernels import FIXED_POINT_SCALE as FIXED_POINT_SCALE_2D
from .kernels import bilinear_weights
from .models import (
    Grid2D,
    ParticleArrays,
    PIC2DDeviceError,
    PIC2DValidationError,
    Species2D,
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


class CommunicatorBackend(ABC):
    """Abstract collective and neighbor-exchange transport contract."""

    @property
    @abstractmethod
    def num_ranks(self) -> int:
        """Number of participating ranks in the communicator."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Human-readable identifier of the transport backend."""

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
    def allreduce_sum(self, arrays: Sequence[np.ndarray]) -> np.ndarray:
        """Element-wise sum reduction across all ranks."""

    @abstractmethod
    def allgather_scalars(self, values: Sequence[float] | np.ndarray) -> np.ndarray:
        """Gather one scalar per rank into a 1-D float64 array of length ``num_ranks``."""


class LocalInMemoryCommunicator(CommunicatorBackend):
    """Deterministic single-process multi-rank communicator for verification and CPU runs.

    Every transferred array is explicitly copied so send and receive buffers
    never alias, mirroring true distributed memory semantics.
    """

    def __init__(self, num_ranks: int) -> None:
        self._num_ranks = _integer("num_ranks", num_ranks, 1)
        self.neighbor_exchanges: int = 0
        self.alltoall_calls: int = 0
        self.allreduce_calls: int = 0
        self.allgather_calls: int = 0
        self.bytes_transferred: int = 0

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

    def allreduce_sum(self, arrays: Sequence[np.ndarray]) -> np.ndarray:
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

    def allgather_scalars(self, values: Sequence[float] | np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != self._num_ranks:
            raise PIC2DValidationError(f"allgather_scalars expects 1-D array of length {self._num_ranks}")
        self.allgather_calls += 1
        self.bytes_transferred += int(arr.nbytes) * self._num_ranks
        return arr.copy()

    def stats(self) -> dict[str, object]:
        return {
            "backend": self.backend_name,
            "num_ranks": self._num_ranks,
            "neighbor_exchanges": self.neighbor_exchanges,
            "alltoall_calls": self.alltoall_calls,
            "allreduce_calls": self.allreduce_calls,
            "allgather_calls": self.allgather_calls,
            "bytes_transferred": self.bytes_transferred,
        }


class NCCLCommunicatorStub(CommunicatorBackend):
    """Multi-GPU NCCL transport adapter contract (PyTorch-dist / CuPy-NCCL).

    Documents and validates the collective wire contract for H100/B200 clusters
    and fails closed with :class:`~cft_revival.pic2d.models.PIC2DDeviceError`
    when invoked without an initialized GPU NCCL process group.

    Planned GPU collective mappings:

    * ``torch_nccl``:
      - ``send_recv_neighbors`` -> ``torch.distributed.batch_isend_irecv``
      - ``alltoall_particles`` -> ``torch.distributed.all_to_all_single`` (counts + packed SoA)
      - ``allreduce_sum`` -> ``torch.distributed.all_reduce(..., op=ReduceOp.SUM)``
      - ``allgather_scalars`` -> ``torch.distributed.all_gather``
    * ``cupy_nccl``:
      - ``send_recv_neighbors`` -> ``nccl.groupStart(); comm.send/recv(); nccl.groupEnd()``
      - ``alltoall_particles`` -> grouped point-to-point NCCL sends/recvs on device streams
      - ``allreduce_sum`` -> ``comm.allReduce(..., nccl.NCCL_SUM)``
      - ``allgather_scalars`` -> ``comm.allGather(...)``
    """

    def __init__(
        self,
        num_ranks: int,
        *,
        backend: Literal["torch_nccl", "cupy_nccl"] = "torch_nccl",
        rank: int = 0,
        device_id: int = 0,
    ) -> None:
        p = _integer("num_ranks", num_ranks, 1)
        if backend not in ("torch_nccl", "cupy_nccl"):
            raise PIC2DValidationError("backend must be 'torch_nccl' or 'cupy_nccl'")
        r = _integer("rank", rank, 0)
        if r >= p:
            raise PIC2DValidationError(f"rank ({r}) must be < num_ranks ({p})")
        dev = _integer("device_id", device_id, 0)
        self._num_ranks = p
        self._backend = backend
        self.rank = r
        self.device_id = dev

    @property
    def num_ranks(self) -> int:
        return self._num_ranks

    @property
    def backend_name(self) -> str:
        return self._backend

    def is_available(self) -> bool:
        """Return ``True`` only when the selected NCCL backend is installed and initialized."""

        if self._backend == "torch_nccl":
            if find_spec("torch") is None:
                return False
            try:
                import torch  # type: ignore[import-not-found]
                import torch.distributed as dist  # type: ignore[import-not-found]

                return bool(
                    torch.cuda.is_available()
                    and dist.is_available()
                    and dist.is_nccl_available()
                    and dist.is_initialized()
                )
            except Exception:  # pragma: no cover - defensive runtime guard
                return False
        if find_spec("cupy") is None:
            return False
        try:
            import cupy.cuda.nccl as nccl  # type: ignore[import-not-found]

            return bool(nccl.available)
        except Exception:  # pragma: no cover - defensive runtime guard
            return False

    def capabilities(self) -> dict[str, object]:
        """Return structured runtime and collective mapping metadata."""

        ops = (
            {
                "neighbor_exchange": "torch.distributed.batch_isend_irecv",
                "particle_migration": "torch.distributed.all_to_all_single",
                "allreduce_sum": "torch.distributed.all_reduce(ReduceOp.SUM)",
                "allgather_scalars": "torch.distributed.all_gather",
            }
            if self._backend == "torch_nccl"
            else {
                "neighbor_exchange": "cupy.cuda.nccl.groupStart/send/recv/groupEnd",
                "particle_migration": "cupy.cuda.nccl grouped send/recv",
                "allreduce_sum": "cupy.cuda.nccl.NcclCommunicator.allReduce(NCCL_SUM)",
                "allgather_scalars": "cupy.cuda.nccl.NcclCommunicator.allGather",
            }
        )
        return {
            "backend": self._backend,
            "available": self.is_available(),
            "rank": self.rank,
            "world_size": self._num_ranks,
            "device_id": self.device_id,
            "collectives": ops,
        }

    def _fail_uninitialized(self, op_name: str) -> None:
        raise PIC2DDeviceError(
            f"NCCLCommunicatorStub({self._backend}) cannot execute '{op_name}': "
            "no live multi-GPU NCCL process group is initialized on this host. "
            "Use LocalInMemoryCommunicator for single-process CPU verification."
        )

    def send_recv_neighbors(
        self,
        send_to_left: Sequence[np.ndarray | None],
        send_to_right: Sequence[np.ndarray | None],
    ) -> tuple[list[np.ndarray | None], list[np.ndarray | None]]:
        self._fail_uninitialized("send_recv_neighbors")
        raise AssertionError("unreachable")  # pragma: no cover

    def alltoall_particles(
        self,
        outbound: Sequence[Mapping[int, Mapping[str, np.ndarray]]],
    ) -> list[dict[int, dict[str, np.ndarray]]]:
        self._fail_uninitialized("alltoall_particles")
        raise AssertionError("unreachable")  # pragma: no cover

    def allreduce_sum(self, arrays: Sequence[np.ndarray]) -> np.ndarray:
        self._fail_uninitialized("allreduce_sum")
        raise AssertionError("unreachable")  # pragma: no cover

    def allgather_scalars(self, values: Sequence[float] | np.ndarray) -> np.ndarray:
        self._fail_uninitialized("allgather_scalars")
        raise AssertionError("unreachable")  # pragma: no cover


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

    def to_dict(self) -> dict[str, object]:
        return {
            "config": self.config.to_dict(),
            "backend": self._communicator.backend_name,
            "z_splits": list(self._z_splits),
            "slabs": [s.to_dict() for s in self._slabs],
        }


__all__ = [
    "AxialDomainDecomposition",
    "CommunicatorBackend",
    "DomainDecompConfig",
    "LocalInMemoryCommunicator",
    "MigrationResult",
    "NCCLCommunicatorStub",
    "RebalanceResult",
    "SubdomainSlab",
    "compute_balanced_splits",
    "load_imbalance",
]
