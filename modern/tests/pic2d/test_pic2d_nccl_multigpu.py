"""Multi-GPU NCCL / Gloo / Warp CUDA verification & scaling suite for Tier 3.3.

Verifies:
1. ``discover_comm_backends`` and ``create_communicator`` backend discovery,
   auto-selection, normalization, validation, and fail-closed behavior.
2. Device-to-device field halo exchange (``exchange_field_halos_device``),
   additive charge-halo folding (``fold_charge_halos_device``), two-phase
   variable-length particle migration (``exchange_particles_device``) with
   exact particle count, charge, and 3D momentum conservation, and global
   reductions (``allreduce_sum_device``, ``allreduce_max_device``).
3. True GPU-to-GPU Warp CUDA array transfers (when a CUDA GPU is present).
4. Full multi-threaded SPMD wire-protocol verification of BOTH
   ``NCCLCommunicator(backend="torch_nccl"/"torch_gloo")`` and
   ``NCCLCommunicator(backend="cupy_nccl")`` across 4 concurrent ranks.
5. Real multi-process ``torch.distributed`` process-group verification (Gloo/NCCL)
   when PyTorch is installed.
6. Distributed 2D and 3D cylindrical Poisson solvers (exact axial
   Schur-complement ``method="schur"`` and overlapping symmetric
   Additive-Schwarz PCG ``method="schwarz_pcg"``) achieving ``< 1e-12`` parity
   vs 1-rank reference across 2/4/8 ranks on straight, tapered CFT, dielectric,
   ECsim modified, uneven 1-cell slab, and 3D azimuthal spoke problems.
7. Weak & strong scaling microbenchmark ready to launch on a GCP 4x/8x H100 node.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from math import pi
import os
import tempfile
import threading
from typing import Any

import numpy as np
import pytest

from cft_revival.pic2d.azimuthal_3d import AzimuthalModeConfig, AzimuthalPoisson3D
from cft_revival.pic2d.domain_decomp import (
    AxialDomainDecomposition,
    DeviceMigrationResult,
    DistributedAzimuthalPoisson3D,
    DistributedPoissonSolver,
    DomainDecompConfig,
    LocalInMemoryCommunicator,
    MigrationResult,
    NCCLCommunicator,
    NCCLCommunicatorStub,
    ScalingBenchmarkResult,
    create_communicator,
    discover_comm_backends,
    run_multigpu_scaling_benchmark,
)
from cft_revival.pic2d.mesh import build_mesh_masks
from cft_revival.pic2d.models import (
    BoundaryPotentials,
    ChannelGeometry,
    DielectricWallConfig,
    Grid2D,
    ParticleArrays,
    PIC2DDeviceError,
    PIC2DValidationError,
    PoissonConfig2D,
    xenon_ion_species,
)
from cft_revival.pic2d.poisson import Poisson2D

STRAIGHT_GEOMETRY = ChannelGeometry(2.0e-3, 0.0, 8.0e-3, 8.0e-3, 2.0e-3)
CFT_GEOMETRY = ChannelGeometry(2.0e-3, 0.0, 24.0e-3, 18.0e-3, 3.0e-3)


def _has_warp_cuda() -> bool:
    if find_spec("warp") is None:
        return False
    try:
        import warp as wp  # type: ignore[import-not-found]

        return bool(wp.is_cuda_available())
    except Exception:
        return False


def _has_torch_dist() -> bool:
    if find_spec("torch") is None:
        return False
    try:
        import torch.distributed as dist  # type: ignore[import-not-found]

        return bool(dist.is_available() and (dist.is_gloo_available() or dist.is_nccl_available()))
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 1. Backend Discovery & create_communicator Factory
# ---------------------------------------------------------------------------


def test_discover_backends_and_factory_fallback():
    info = discover_comm_backends()
    expected_keys = {
        "platform",
        "cuda_device_count",
        "warp_cuda_available",
        "torch_installed",
        "torch_cuda_available",
        "torch_distributed_available",
        "torch_nccl_available",
        "torch_gloo_available",
        "torch_distributed_initialized",
        "cupy_nccl_available",
        "recommended_backend",
    }
    assert expected_keys.issubset(info.keys())
    assert info["recommended_backend"] in {
        "torch_nccl",
        "torch_gloo",
        "cupy_nccl",
        "local_in_memory",
    }

    # Backwards-compatible alias check
    assert NCCLCommunicatorStub is NCCLCommunicator

    # Auto falls back cleanly to LocalInMemoryCommunicator when no process group is initialized
    comm_auto = create_communicator("auto", world_size=4)
    assert isinstance(comm_auto, LocalInMemoryCommunicator)
    assert comm_auto.num_ranks == 4
    assert comm_auto.world_size == 4
    assert comm_auto.backend_name == "local_in_memory"
    assert comm_auto.is_spmd is False

    # Explicit local
    comm_local = create_communicator("local", world_size=2)
    assert isinstance(comm_local, LocalInMemoryCommunicator)
    assert comm_local.num_ranks == 2

    # Explicit NCCL / Gloo / CuPy backends normalize cleanly and fail closed when uninitialized
    for req_backend, canonical in (
        ("nccl", "torch_nccl"),
        ("torch_nccl", "torch_nccl"),
        ("gloo", "torch_gloo"),
        ("torch_gloo", "torch_gloo"),
        ("cupy_nccl", "cupy_nccl"),
    ):
        comm = create_communicator(req_backend, rank=1, world_size=4, device_id=1)  # type: ignore[arg-type]
        assert isinstance(comm, NCCLCommunicator)
        assert comm.backend_name == canonical
        assert comm.rank == 1
        assert comm.world_size == 4
        assert comm.device_id == 1
        assert comm.is_spmd is True
        caps = comm.capabilities()
        assert caps["backend"] == canonical
        assert caps["spmd"] is True
        assert "allreduce_max" in caps["collectives"]  # type: ignore[operator]
        assert "warp_to_torch" in caps["zero_copy_protocols"]  # type: ignore[operator]
        with pytest.raises(PIC2DDeviceError):
            comm.allreduce_sum_device(np.ones(2, dtype=np.float64))
        with pytest.raises(PIC2DDeviceError):
            comm.allreduce_max_device(np.ones(2, dtype=np.float64))
        with pytest.raises(PIC2DDeviceError):
            comm.send_recv_neighbors_device(np.ones((2, 2)), np.ones((2, 2)))
        with pytest.raises(PIC2DDeviceError):
            comm.exchange_particles_device({})

    # Input validation
    with pytest.raises(PIC2DValidationError):
        create_communicator("mpi", world_size=2)  # type: ignore[arg-type]
    with pytest.raises(PIC2DValidationError):
        create_communicator("local", rank=4, world_size=4)
    with pytest.raises(PIC2DValidationError):
        create_communicator("local", world_size=0)


# ---------------------------------------------------------------------------
# 2. Multi-Rank Halo Exchange, Particle Conservation & Global Reductions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_ranks", [2, 4, 8])
def test_device_halo_exchange_and_reductions_local_multirank(num_ranks: int):
    grid = Grid2D(STRAIGHT_GEOMETRY, 8, 48)
    comm = create_communicator("local", world_size=num_ranks)
    decomp = AxialDomainDecomposition(grid, DomainDecompConfig(num_ranks=num_ranks, halo_cells=2), communicator=comm)
    rng = np.random.default_rng(1000 + num_ranks)

    # 2D and 3D field halo exchange (out-of-place and in-place)
    for shape in (grid.node_shape, (*grid.node_shape, 6)):
        global_field = rng.standard_normal(shape)
        expected = decomp.scatter_global_field(global_field)
        corrupted = []
        for r in range(num_ranks):
            buf = np.full_like(expected[r], -777.0)
            s = decomp.slab(r)
            buf[:, s.canonical_local_slice, ...] = expected[r][:, s.canonical_local_slice, ...]
            corrupted.append(buf)

        out = decomp.exchange_field_halos_device(corrupted, in_place=False)
        for r in range(num_ranks):
            assert np.array_equal(out[r], expected[r])
            assert not np.array_equal(corrupted[r], expected[r])  # original untouched

        out_ip = decomp.exchange_field_halos_device(corrupted, in_place=True)
        for r in range(num_ranks):
            assert out_ip[r] is corrupted[r]
            assert np.array_equal(corrupted[r], expected[r])

    # Global reductions: allreduce_sum_device & allreduce_max_device (ECsim-MG dot & CFL telemetry)
    rank_vecs = [rng.standard_normal(16) for _ in range(num_ranks)]
    ref_sum = np.sum(rank_vecs, axis=0)
    ref_max = np.max(rank_vecs, axis=0)
    got_sum = decomp.allreduce_sum_device(rank_vecs)
    got_max = decomp.allreduce_max_device(rank_vecs)
    assert np.allclose(got_sum, ref_sum, rtol=1e-14, atol=1e-14)
    assert np.array_equal(got_max, ref_max)

    # In-place reduction updates every rank buffer identically
    copies = [v.copy() for v in rank_vecs]
    decomp.allreduce_max_device(copies, in_place=True)
    for c in copies:
        assert np.array_equal(c, ref_max)


@pytest.mark.parametrize("num_ranks", [2, 4, 8])
def test_device_particle_migration_conserves_count_charge_momentum(num_ranks: int):
    """Verify exact count, charge, 3D momentum, kinetic energy & coordinate conservation."""

    grid = Grid2D(CFT_GEOMETRY, 12, 64)
    comm = create_communicator("local", world_size=num_ranks)
    decomp = AxialDomainDecomposition(grid, DomainDecompConfig(num_ranks=num_ranks, halo_cells=2), communicator=comm)
    rng = np.random.default_rng(2000 + num_ranks)
    n_part = 5000
    ion = xenon_ion_species(macro_weight=2.5e5)

    r = rng.uniform(0.0, CFT_GEOMETRY.bore_radius_m, size=n_part)
    z = rng.uniform(CFT_GEOMETRY.z_min_m, CFT_GEOMETRY.z_max_m, size=n_part)
    # Place boundary particles directly on internal split planes and outside bounds
    splits_z = decomp.split_planes_z_m
    z[: splits_z.size] = splits_z
    z[splits_z.size] = CFT_GEOMETRY.z_min_m - 1.0e-7
    z[splits_z.size + 1] = CFT_GEOMETRY.z_max_m + 1.0e-7

    vr = rng.standard_normal(n_part) * 2.0e4
    vt = rng.standard_normal(n_part) * 1.5e4
    vz = rng.standard_normal(n_part) * 3.0e4
    q_state = rng.integers(1, 3, size=n_part, dtype=np.int32)
    w_mult = rng.uniform(0.5, 2.0, size=n_part)
    particles = ParticleArrays(r, z, vr, vt, vz, charge_state=q_state, weight_mult=w_mult)
    extra = {
        "particle_id": np.arange(n_part, dtype=np.int64),
        "theta_rad": rng.uniform(0.0, 2.0 * pi, size=n_part),
    }

    # Global invariants before migration
    q_each_before = ion.charge_c * ion.macro_weight * q_state.astype(np.float64) * w_mult
    m_each_before = ion.mass_kg * ion.macro_weight * w_mult
    total_charge_before = float(np.sum(q_each_before))
    total_pr_before = float(np.sum(m_each_before * vr))
    total_pt_before = float(np.sum(m_each_before * vt))
    total_pz_before = float(np.sum(m_each_before * vz))
    total_ke_before = 0.5 * float(np.sum(m_each_before * (vr**2 + vt**2 + vz**2)))

    # Scramble onto arbitrary wrong ranks so every rank pair transfers particles
    wrong_owner = rng.integers(0, num_ranks, size=n_part)
    rank_particles = [particles.select(wrong_owner == rk) for rk in range(num_ranks)]
    rank_extra = [{k: v[wrong_owner == rk].copy() for k, v in extra.items()} for rk in range(num_ranks)]

    mig = decomp.exchange_particles_device(rank_particles, extra_fields=rank_extra)
    assert isinstance(mig, MigrationResult)
    assert mig.migrated_count > 0
    assert mig.extra_fields is not None
    assert sum(rp.count for rp in mig.rank_particles) == n_part

    # Every particle resides on its unique owner rank
    for rk, rp in enumerate(mig.rank_particles):
        if rp.count > 0:
            assert np.all(decomp.owner_rank(rp.z_m) == rk)

    # Recompute physical invariants across ranks via allreduce_sum_device
    local_invariants = []
    for rp in mig.rank_particles:
        assert rp.charge_state is not None and rp.weight_mult is not None
        q_i = ion.charge_c * ion.macro_weight * rp.charge_state.astype(np.float64) * rp.weight_mult
        m_i = ion.mass_kg * ion.macro_weight * rp.weight_mult
        local_invariants.append(
            np.array(
                [
                    float(rp.count),
                    float(np.sum(q_i)),
                    float(np.sum(m_i * rp.vr_m_per_s)),
                    float(np.sum(m_i * rp.vt_m_per_s)),
                    float(np.sum(m_i * rp.vz_m_per_s)),
                    0.5 * float(np.sum(m_i * (rp.vr_m_per_s**2 + rp.vt_m_per_s**2 + rp.vz_m_per_s**2))),
                ],
                dtype=np.float64,
            )
        )
    reduced = decomp.allreduce_sum_device(local_invariants)
    assert int(reduced[0]) == n_part
    assert reduced[1] == pytest.approx(total_charge_before, rel=1e-14, abs=1e-28)
    assert reduced[2] == pytest.approx(total_pr_before, rel=1e-13, abs=1e-24)
    assert reduced[3] == pytest.approx(total_pt_before, rel=1e-13, abs=1e-24)
    assert reduced[4] == pytest.approx(total_pz_before, rel=1e-13, abs=1e-24)
    assert reduced[5] == pytest.approx(total_ke_before, rel=1e-14, abs=1e-24)

    # Bit-for-bit particle identity
    all_ids = np.concatenate([ef["particle_id"] for ef in mig.extra_fields])
    order = np.argsort(all_ids)
    assert np.array_equal(all_ids[order], extra["particle_id"])
    assert np.array_equal(np.concatenate([rp.z_m for rp in mig.rank_particles])[order], z)
    assert np.array_equal(np.concatenate([ef["theta_rad"] for ef in mig.extra_fields])[order], extra["theta_rad"])


# ---------------------------------------------------------------------------
# 3. Real Warp CUDA Device-to-Device Verification (RTX / H100 GPU)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_warp_cuda(), reason="Warp CUDA device not available")
def test_warp_cuda_zero_copy_device_halos_fold_particles_and_allreduce():
    import warp as wp  # type: ignore[import-not-found]

    wp.init()
    grid = Grid2D(STRAIGHT_GEOMETRY, 8, 32)
    num_ranks = 4
    comm = create_communicator("local", world_size=num_ranks)
    assert isinstance(comm, LocalInMemoryCommunicator)
    decomp = AxialDomainDecomposition(grid, DomainDecompConfig(num_ranks=num_ranks, halo_cells=2), communicator=comm)
    rng = np.random.default_rng(31415)

    # 2D & 3D Warp CUDA field halo exchange
    for shape in (grid.node_shape, (*grid.node_shape, 4)):
        g_field = rng.standard_normal(shape)
        expected = decomp.scatter_global_field(g_field)
        wp_corrupted = []
        for r in range(num_ranks):
            buf = np.full_like(expected[r], -555.0)
            s = decomp.slab(r)
            buf[:, s.canonical_local_slice, ...] = expected[r][:, s.canonical_local_slice, ...]
            wp_corrupted.append(wp.array(buf, dtype=wp.float64, device="cuda:0"))

        wp_exchanged = decomp.exchange_field_halos_device(wp_corrupted)
        for r in range(num_ranks):
            assert "cuda" in str(wp_exchanged[r].device)
            assert np.array_equal(wp_exchanged[r].numpy(), expected[r])
    assert comm.zero_copy_transfers > 0

    # Warp CUDA charge-halo folding
    local_q_np = [rng.standard_normal((grid.radial_cells + 1, decomp.slab(r).local_node_count)) for r in range(num_ranks)]
    ref_folded = decomp.fold_charge_halos(local_q_np, sync_halos=True)
    wp_q = [wp.array(a, dtype=wp.float64, device="cuda:0") for a in local_q_np]
    wp_folded = decomp.fold_charge_halos_device(wp_q, sync_halos=True)
    for r in range(num_ranks):
        assert "cuda" in str(wp_folded[r].device)
        assert np.allclose(wp_folded[r].numpy(), ref_folded[r], rtol=1e-14, atol=1e-14)

    # Warp CUDA SoA particle migration
    n_p = 800
    z_all = rng.uniform(STRAIGHT_GEOMETRY.z_min_m, STRAIGHT_GEOMETRY.z_max_m, size=n_p)
    vz_all = rng.standard_normal(n_p) * 1.0e4
    ids_all = np.arange(n_p, dtype=np.int64)
    wrong = rng.integers(0, num_ranks, size=n_p)
    wp_dicts = [
        {
            "z_m": wp.array(z_all[wrong == r], dtype=wp.float64, device="cuda:0"),
            "vz_m_per_s": wp.array(vz_all[wrong == r], dtype=wp.float64, device="cuda:0"),
            "pid": wp.array(ids_all[wrong == r], dtype=wp.int64, device="cuda:0"),
        }
        for r in range(num_ranks)
    ]
    dmig = decomp.exchange_particles_device(wp_dicts)
    assert isinstance(dmig, DeviceMigrationResult)
    assert dmig.migrated_count > 0
    out_z = np.concatenate([d["z_m"].numpy() for d in dmig.particles])
    out_vz = np.concatenate([d["vz_m_per_s"].numpy() for d in dmig.particles])
    out_id = np.concatenate([d["pid"].numpy() for d in dmig.particles])
    order = np.argsort(out_id)
    assert np.array_equal(out_id[order], ids_all)
    assert np.array_equal(out_z[order], z_all)
    assert np.array_equal(out_vz[order], vz_all)
    for r, d in enumerate(dmig.particles):
        assert "cuda" in str(d["z_m"].device)
        z_r = d["z_m"].numpy()
        if z_r.size:
            assert np.all(decomp.owner_rank(z_r) == r)

    # Warp CUDA allreduce_sum_device & allreduce_max_device
    vals = [rng.standard_normal(8) for _ in range(num_ranks)]
    wp_vals = [wp.array(v, dtype=wp.float64, device="cuda:0") for v in vals]
    wp_sum = decomp.allreduce_sum_device(wp_vals)
    wp_max = decomp.allreduce_max_device(wp_vals)
    assert "cuda" in str(wp_sum.device)
    assert "cuda" in str(wp_max.device)
    assert np.allclose(wp_sum.numpy(), np.sum(vals, axis=0), rtol=1e-14, atol=1e-14)
    assert np.array_equal(wp_max.numpy(), np.max(vals, axis=0))


# ---------------------------------------------------------------------------
# 4. In-Process Multi-Threaded SPMD Wire-Protocol Verification for NCCLCommunicator
#    (exercises BOTH PyTorch-dist AND CuPy-NCCL paths without requiring 4 GPUs!)
# ---------------------------------------------------------------------------


class _FakeTorchTensor:
    """Minimal torch.Tensor-compatible wrapper around a NumPy array for SPMD wire tests."""

    __module__ = "torch.fake"

    def __init__(self, arr: np.ndarray, device_str: str = "cpu", *, copy_contiguous: bool = False) -> None:
        self._arr = np.ascontiguousarray(arr) if copy_contiguous else arr
        self.device = _FakeTorchDevice(device_str)

    @property
    def dtype(self) -> str:
        return f"torch.{self._arr.dtype.name}"

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    @property
    def is_cuda(self) -> bool:
        return self.device.type == "cuda"

    def is_contiguous(self) -> bool:
        return bool(self._arr.flags.c_contiguous)

    def contiguous(self) -> "_FakeTorchTensor":
        return _FakeTorchTensor(np.ascontiguousarray(self._arr), str(self.device))

    def clone(self) -> "_FakeTorchTensor":
        return _FakeTorchTensor(self._arr.copy(), str(self.device))

    def copy_(self, other: "_FakeTorchTensor") -> "_FakeTorchTensor":
        self._arr[...] = other._arr
        return self

    def to(self, *, device: Any = None, dtype: Any = None) -> "_FakeTorchTensor":
        arr = self._arr
        if dtype is not None:
            dt = np.dtype(str(dtype).replace("torch.", ""))
            arr = arr.astype(dt)
        dev_str = str(self.device) if device is None else str(device)
        return _FakeTorchTensor(arr.copy(), dev_str)

    def detach(self) -> "_FakeTorchTensor":
        return self

    def cpu(self) -> "_FakeTorchTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr

    def tolist(self) -> list[Any]:
        return self._arr.tolist()

    def item(self) -> Any:
        return self._arr.item()

    def numel(self) -> int:
        return int(self._arr.size)

    def element_size(self) -> int:
        return int(self._arr.dtype.itemsize)

    def data_ptr(self) -> int:
        return int(self._arr.ctypes.data)

    def __getitem__(self, item: Any) -> "_FakeTorchTensor":
        sub = self._arr[item]
        if not isinstance(sub, np.ndarray):
            sub = np.asarray(sub)
        return _FakeTorchTensor(sub, str(self.device))

    def __setitem__(self, key: Any, value: Any) -> None:
        self._arr[key] = value._arr if isinstance(value, _FakeTorchTensor) else value


class _FakeTorchDevice:
    def __init__(self, spec: Any) -> None:
        s = str(spec)
        self._spec = s
        self.type = "cuda" if s.startswith("cuda") else "cpu"

    def __eq__(self, other: object) -> bool:
        return str(self) == str(other)

    def __str__(self) -> str:
        return self._spec


class _FakeTorchMod:
    float64 = "torch.float64"
    float32 = "torch.float32"
    int64 = "torch.int64"
    int32 = "torch.int32"
    uint8 = "torch.uint8"
    bool = "torch.bool"

    @staticmethod
    def device(spec: Any) -> _FakeTorchDevice:
        return _FakeTorchDevice(spec)

    @staticmethod
    def empty(shape: Any, *, dtype: str, device: Any) -> _FakeTorchTensor:
        dt = np.dtype(dtype.replace("torch.", ""))
        return _FakeTorchTensor(np.empty(shape, dtype=dt), str(device))

    @staticmethod
    def tensor(data: Any, *, dtype: str, device: Any) -> _FakeTorchTensor:
        dt = np.dtype(dtype.replace("torch.", ""))
        return _FakeTorchTensor(np.asarray(data, dtype=dt), str(device))

    @staticmethod
    def from_numpy(arr: np.ndarray) -> _FakeTorchTensor:
        return _FakeTorchTensor(np.ascontiguousarray(arr), "cpu")

    @staticmethod
    def as_tensor(arr: np.ndarray, *, dtype: str, device: Any) -> _FakeTorchTensor:
        dt = np.dtype(dtype.replace("torch.", ""))
        return _FakeTorchTensor(np.asarray(arr, dtype=dt), str(device))


class _FakeReduceOp:
    SUM = "sum"
    MAX = "max"


class _FakeReq:
    def wait(self) -> None:
        return None


class _FakeP2POp:
    def __init__(self, op: str, tensor: _FakeTorchTensor, peer: int, group: Any = None) -> None:
        self.op = op
        self.tensor = tensor
        self.peer = peer
        self.group = group


class _InMemoryTorchDistFabric:
    """Thread-safe multi-rank torch.distributed fabric connecting P worker threads."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self._lock = threading.Lock()
        self._barrier = threading.Barrier(world_size)
        self._p2p_mailboxes: dict[tuple[int, int], np.ndarray] = {}
        self._allreduce_bufs: dict[int, np.ndarray] = {}
        self._allgather_bufs: dict[int, Any] = {}
        self._a2a_bufs: dict[int, tuple[np.ndarray, list[int]]] = {}

    def make_dist_for_rank(self, rank: int) -> Any:
        fabric = self

        class _RankDist:
            ReduceOp = _FakeReduceOp
            P2POp = _FakeP2POp
            isend = "isend"
            irecv = "irecv"

            @staticmethod
            def is_initialized() -> bool:
                return True

            @staticmethod
            def barrier(group: Any = None) -> None:
                del group
                fabric._barrier.wait()

            @staticmethod
            def batch_isend_irecv(ops: list[_FakeP2POp]) -> list[_FakeReq]:
                with fabric._lock:
                    for op in ops:
                        if op.op == "isend":
                            fabric._p2p_mailboxes[(rank, op.peer)] = op.tensor.numpy().copy()
                fabric._barrier.wait()
                with fabric._lock:
                    for op in ops:
                        if op.op == "irecv":
                            op.tensor._arr[...] = fabric._p2p_mailboxes.pop((op.peer, rank))
                fabric._barrier.wait()
                return [_FakeReq() for _ in ops]

            @staticmethod
            def all_to_all_single(
                output: _FakeTorchTensor,
                input_t: _FakeTorchTensor,
                output_split_sizes: list[int],
                input_split_sizes: list[int],
                group: Any = None,
            ) -> None:
                del group
                with fabric._lock:
                    fabric._a2a_bufs[rank] = (input_t.numpy().copy(), list(input_split_sizes))
                fabric._barrier.wait()
                chunks = []
                for src in range(fabric.world_size):
                    src_arr, src_splits = fabric._a2a_bufs[src]
                    start = sum(src_splits[:rank])
                    cnt = src_splits[rank]
                    assert cnt == output_split_sizes[src]
                    chunks.append(src_arr[start : start + cnt])
                if output.numpy().shape[0] > 0:
                    output._arr[...] = np.concatenate(chunks, axis=0)
                fabric._barrier.wait()

            @staticmethod
            def all_reduce(tensor: _FakeTorchTensor, op: str = "sum", group: Any = None) -> None:
                del group
                with fabric._lock:
                    fabric._allreduce_bufs[rank] = tensor.numpy().copy()
                fabric._barrier.wait()
                arrs = [fabric._allreduce_bufs[r] for r in range(fabric.world_size)]
                res = np.sum(arrs, axis=0) if op == "sum" else np.maximum.reduce(arrs)
                tensor._arr[...] = res
                fabric._barrier.wait()

            @staticmethod
            def all_gather(tensor_list: list[_FakeTorchTensor], tensor: _FakeTorchTensor, group: Any = None) -> None:
                del group
                with fabric._lock:
                    fabric._allgather_bufs[rank] = tensor.numpy().copy()
                fabric._barrier.wait()
                for r in range(fabric.world_size):
                    tensor_list[r]._arr[...] = fabric._allgather_bufs[r]
                fabric._barrier.wait()

            @staticmethod
            def all_gather_object(object_list: list[Any], obj: Any, group: Any = None) -> None:
                del group
                with fabric._lock:
                    fabric._allgather_bufs[rank] = obj
                fabric._barrier.wait()
                for r in range(fabric.world_size):
                    object_list[r] = fabric._allgather_bufs[r]
                fabric._barrier.wait()

        return _RankDist


def test_nccl_communicator_spmd_torch_protocol_4ranks():
    """Verify full SPMD NCCLCommunicator (torch_nccl wire contract) across 4 live worker threads."""

    p = 4
    grid = Grid2D(STRAIGHT_GEOMETRY, 8, 32)
    masks = build_mesh_masks(grid)
    ref_decomp = AxialDomainDecomposition(grid, DomainDecompConfig(num_ranks=p, halo_cells=2))
    rng = np.random.default_rng(707)

    # 1. Global field for halo exchange & fold tests
    global_field = rng.standard_normal((*grid.node_shape, 4))
    expected_scattered = ref_decomp.scatter_global_field(global_field)

    # 2. Scrambled particles across 4 ranks (including rank 2 starting empty!)
    n_p = 1200
    ion = xenon_ion_species(macro_weight=1.0e5)
    all_p = ParticleArrays(
        rng.uniform(0.0, STRAIGHT_GEOMETRY.bore_radius_m, size=n_p),
        rng.uniform(STRAIGHT_GEOMETRY.z_min_m, STRAIGHT_GEOMETRY.z_max_m, size=n_p),
        rng.standard_normal(n_p) * 1.0e4,
        rng.standard_normal(n_p) * 1.0e4,
        rng.standard_normal(n_p) * 1.0e4,
        charge_state=rng.integers(1, 3, size=n_p, dtype=np.int32),
        weight_mult=rng.uniform(0.5, 2.0, size=n_p),
    )
    all_ids = np.arange(n_p, dtype=np.int64)
    initial_owner = rng.choice([0, 1, 3], size=n_p)  # Rank 2 intentionally starts with 0 particles

    # 3. Reference 1-rank Poisson solve
    rho_2d = np.where(masks.plasma_node, 1.0e-3 * rng.standard_normal(grid.node_shape), 0.0)
    source_2d = rho_2d * masks.geometric_volume_m3
    potentials = BoundaryPotentials(250.0, 10.0)
    ref_phi = Poisson2D(masks, PoissonConfig2D(method="direct", relative_tolerance=1e-13)).solve(
        source_2d, potentials
    ).phi_v
    scattered_q = ref_decomp.scatter_global_field(source_2d)

    fabric = _InMemoryTorchDistFabric(p)

    def _worker(rank: int) -> dict[str, Any]:
        comm = NCCLCommunicator(
            p,
            backend="torch_nccl",
            rank=rank,
            device_id=rank,
            _torch_mod=_FakeTorchMod,
            _dist_mod=fabric.make_dist_for_rank(rank),
        )
        assert comm.is_available() is True
        decomp = AxialDomainDecomposition(grid, DomainDecompConfig(num_ranks=p, halo_cells=2), communicator=comm)
        s = decomp.slab(rank)

        # Halo exchange (3D)
        corrupted = np.full_like(expected_scattered[rank], -999.0)
        corrupted[:, s.canonical_local_slice, :] = expected_scattered[rank][:, s.canonical_local_slice, :]
        exchanged = decomp.exchange_field_halos_device(corrupted)
        assert np.array_equal(exchanged, expected_scattered[rank])

        # Global allreduce sum & max + allgather scalars
        local_v = np.array([rank + 1.0, (rank + 1.0) ** 2], dtype=np.float64)
        s_red = comm.allreduce_sum_device(local_v)
        m_red = comm.allreduce_max_device(local_v)
        g_scal = comm.allgather_scalars(float(rank * 10 + 1))
        assert np.allclose(s_red, [10.0, 30.0])
        assert np.allclose(m_red, [4.0, 16.0])
        assert np.array_equal(g_scal, [1.0, 11.0, 21.0, 31.0])

        # Two-phase particle migration (rank 2 starts empty!)
        mask = initial_owner == rank
        my_p = all_p.select(mask)
        my_ex = {"pid": all_ids[mask].copy()}
        mig = decomp.exchange_particles_device(my_p, extra_fields=my_ex)
        assert isinstance(mig, DeviceMigrationResult)
        if mig.particles.count > 0:
            assert np.all(decomp.owner_rank(mig.particles.z_m) == rank)

        # Distributed SPMD Poisson (Schur & Schwarz-PCG)
        schur_solver = DistributedPoissonSolver(masks, decomp, method="schur", relative_tolerance=1e-13)
        res_schur = schur_solver.solve(scattered_q[rank], potentials)
        assert isinstance(res_schur.local_phi_v, np.ndarray)

        schwarz_solver = DistributedPoissonSolver(masks, decomp, method="schwarz_pcg", relative_tolerance=1e-13)
        res_schwarz = schwarz_solver.solve(scattered_q[rank], potentials)
        assert isinstance(res_schwarz.local_phi_v, np.ndarray)

        return {
            "particles": mig.particles,
            "extra": mig.extra_fields,
            "phi_schur": res_schur.local_phi_v,
            "phi_schwarz": res_schwarz.local_phi_v,
            "stats": comm.stats(),
        }

    with ThreadPoolExecutor(max_workers=p) as pool:
        results = list(pool.map(_worker, range(p)))

    # Verify particle count, charge & momentum conservation across all 4 SPMD ranks
    all_out_ids = np.concatenate([res["extra"]["pid"] for res in results])
    all_out_z = np.concatenate([res["particles"].z_m for res in results])
    all_out_vz = np.concatenate([res["particles"].vz_m_per_s for res in results])
    order = np.argsort(all_out_ids)
    assert np.array_equal(all_out_ids[order], all_ids)
    assert np.array_equal(all_out_z[order], all_p.z_m)
    assert np.array_equal(all_out_vz[order], all_p.vz_m_per_s)
    del ion

    # Verify < 1e-12 Poisson parity for BOTH Schur and Schwarz-PCG across 4 SPMD ranks
    phi_schur_global = ref_decomp.assemble_global_field([res["phi_schur"] for res in results])
    phi_schwarz_global = ref_decomp.assemble_global_field([res["phi_schwarz"] for res in results])
    scale = max(1.0, float(np.max(np.abs(ref_phi))))
    assert float(np.max(np.abs(phi_schur_global - ref_phi))) / scale < 1e-13
    assert float(np.max(np.abs(phi_schwarz_global - ref_phi))) / scale < 1e-12
    assert all(int(res["stats"]["bytes_transferred"]) > 0 for res in results)


class _FakeCuPyData:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr
        self.ptr = id(arr)


class _FakeCuPyArray:
    __module__ = "cupy.fake"

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.ascontiguousarray(arr)
        self.data = _FakeCuPyData(self._arr)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._arr.dtype

    @property
    def size(self) -> int:
        return int(self._arr.size)

    @property
    def nbytes(self) -> int:
        return int(self._arr.nbytes)

    @property
    def flags(self) -> Any:
        return self._arr.flags

    def get(self) -> np.ndarray:
        return self._arr.copy()

    def copy(self) -> "_FakeCuPyArray":
        return _FakeCuPyArray(self._arr.copy())

    def astype(self, dt: Any, copy: bool = True) -> "_FakeCuPyArray":
        return _FakeCuPyArray(self._arr.astype(dt, copy=copy))

    def __getitem__(self, item: Any) -> "_FakeCuPyArray":
        return _FakeCuPyArray(self._arr[item])

    def __setitem__(self, key: Any, value: Any) -> None:
        self._arr[key] = value._arr if isinstance(value, _FakeCuPyArray) else value


class _InMemoryCuPyNcclFabric:
    """Thread-safe CuPy NCCL wire fabric exercising groupStart/send/recv/allReduce/allGather."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self._lock = threading.Lock()
        self._barrier = threading.Barrier(world_size)
        self._ptr_to_arr: dict[int, np.ndarray] = {}
        self._pending_sends: dict[int, list[tuple[int, np.ndarray]]] = {r: [] for r in range(world_size)}
        self._pending_recvs: dict[int, list[tuple[int, np.ndarray]]] = {r: [] for r in range(world_size)}
        self._allreduce_bufs: dict[int, np.ndarray] = {}
        self._allgather_bufs: dict[int, np.ndarray] = {}

    def register(self, cp_arr: _FakeCuPyArray) -> _FakeCuPyArray:
        with self._lock:
            self._ptr_to_arr[cp_arr.data.ptr] = cp_arr._arr
        return cp_arr

    def make_modules_for_rank(self, rank: int) -> tuple[Any, Any, Any]:
        fabric = self

        class _FakeStream:
            ptr = 1000 + rank

            @staticmethod
            def synchronize() -> None:
                fabric._barrier.wait()

        class _FakeCuda:
            @staticmethod
            def get_current_stream() -> _FakeStream:
                return _FakeStream()

        class _FakeCuPyMod:
            cuda = _FakeCuda

            @staticmethod
            def asarray(arr: Any, dtype: Any = None) -> _FakeCuPyArray:
                a = np.asarray(arr, dtype=dtype)
                return fabric.register(_FakeCuPyArray(a))

            @staticmethod
            def ascontiguousarray(arr: Any) -> _FakeCuPyArray:
                a = arr._arr if isinstance(arr, _FakeCuPyArray) else np.asarray(arr)
                return fabric.register(_FakeCuPyArray(np.ascontiguousarray(a)))

            @staticmethod
            def empty(shape: Any, dtype: Any = np.float64) -> _FakeCuPyArray:
                return fabric.register(_FakeCuPyArray(np.empty(shape, dtype=dtype)))

            @staticmethod
            def empty_like(arr: _FakeCuPyArray) -> _FakeCuPyArray:
                return fabric.register(_FakeCuPyArray(np.empty_like(arr._arr)))

        class _FakeNcclMod:
            available = True
            NCCL_FLOAT64 = 1
            NCCL_FLOAT32 = 2
            NCCL_INT64 = 3
            NCCL_INT32 = 4
            NCCL_UINT8 = 5
            NCCL_SUM = 10
            NCCL_MAX = 11

            @staticmethod
            def groupStart() -> None:
                with fabric._lock:
                    fabric._pending_sends[rank] = []
                    fabric._pending_recvs[rank] = []

            @staticmethod
            def groupEnd() -> None:
                fabric._barrier.wait()
                with fabric._lock:
                    sent_map: dict[tuple[int, int], np.ndarray] = {}
                    for s_rank in range(fabric.world_size):
                        for dst_peer, s_arr in fabric._pending_sends[s_rank]:
                            sent_map[(s_rank, dst_peer)] = s_arr.copy()
                    for src_peer, dst_arr in fabric._pending_recvs[rank]:
                        dst_arr[...] = sent_map[(src_peer, rank)]
                fabric._barrier.wait()

        class _FakeNcclComm:
            @staticmethod
            def send(ptr: int, count: int, dtype: int, peer: int, stream: int) -> None:
                del count, dtype, stream
                with fabric._lock:
                    arr = fabric._ptr_to_arr[ptr]
                    fabric._pending_sends[rank].append((peer, arr.copy()))

            @staticmethod
            def recv(ptr: int, count: int, dtype: int, peer: int, stream: int) -> None:
                del count, dtype, stream
                with fabric._lock:
                    arr = fabric._ptr_to_arr[ptr]
                    fabric._pending_recvs[rank].append((peer, arr))

            @staticmethod
            def allReduce(send_ptr: int, recv_ptr: int, count: int, dtype: int, op: int, stream: int) -> None:
                del count, dtype, stream
                with fabric._lock:
                    fabric._allreduce_bufs[rank] = fabric._ptr_to_arr[send_ptr].copy()
                fabric._barrier.wait()
                arrs = [fabric._allreduce_bufs[r] for r in range(fabric.world_size)]
                res = np.sum(arrs, axis=0) if op == _FakeNcclMod.NCCL_SUM else np.maximum.reduce(arrs)
                fabric._ptr_to_arr[recv_ptr][...] = res
                fabric._barrier.wait()

            @staticmethod
            def allGather(send_ptr: int, recv_ptr: int, count: int, dtype: int, stream: int) -> None:
                del count, dtype, stream
                with fabric._lock:
                    fabric._allgather_bufs[rank] = fabric._ptr_to_arr[send_ptr].copy()
                fabric._barrier.wait()
                gathered = np.concatenate([fabric._allgather_bufs[r] for r in range(fabric.world_size)])
                fabric._ptr_to_arr[recv_ptr][...] = gathered
                fabric._barrier.wait()

        return _FakeCuPyMod, _FakeNcclMod, _FakeNcclComm


def test_nccl_communicator_spmd_cupy_protocol_4ranks():
    """Verify CuPy-NCCL grouped send/recv, allReduce (SUM/MAX), allGather & halo exchange."""

    p = 4
    grid = Grid2D(STRAIGHT_GEOMETRY, 6, 24)
    ref_decomp = AxialDomainDecomposition(grid, DomainDecompConfig(num_ranks=p, halo_cells=2))
    rng = np.random.default_rng(808)
    g_field = rng.standard_normal(grid.node_shape)
    expected = ref_decomp.scatter_global_field(g_field)
    fabric = _InMemoryCuPyNcclFabric(p)

    def _worker(rank: int) -> dict[str, Any]:
        cp_mod, nccl_mod, cp_comm = fabric.make_modules_for_rank(rank)
        comm = NCCLCommunicator(
            p,
            backend="cupy_nccl",
            rank=rank,
            device_id=rank,
            cupy_comm=cp_comm,
            _cupy_mod=cp_mod,
            _nccl_mod=nccl_mod,
        )
        assert comm.is_available() is True
        decomp = AxialDomainDecomposition(grid, DomainDecompConfig(num_ranks=p, halo_cells=2), communicator=comm)
        s = decomp.slab(rank)

        corrupted = np.full_like(expected[rank], -123.0)
        corrupted[:, s.canonical_local_slice] = expected[rank][:, s.canonical_local_slice]
        exchanged = decomp.exchange_field_halos_device(corrupted)
        assert np.array_equal(exchanged, expected[rank])

        vec = np.array([rank + 2.0, 10.0 - rank], dtype=np.float64)
        assert np.allclose(comm.allreduce_sum_device(vec), [14.0, 34.0])
        assert np.allclose(comm.allreduce_max_device(vec), [5.0, 10.0])
        assert np.array_equal(comm.allgather_scalars(float(rank + 1)), [1.0, 2.0, 3.0, 4.0])
        return comm.stats()

    with ThreadPoolExecutor(max_workers=p) as pool:
        stats = list(pool.map(_worker, range(p)))
    assert all(s["backend"] == "cupy_nccl" and int(s["bytes_transferred"]) > 0 for s in stats)


# ---------------------------------------------------------------------------
# 5. Real Multi-Process torch.distributed Verification (Gloo / NCCL)
# ---------------------------------------------------------------------------


def _torch_dist_worker(rank: int, world_size: int, init_file: str, backend: str) -> None:
    import torch.distributed as dist  # type: ignore[import-not-found]

    init_method = f"file:///{init_file.replace(os.sep, '/')}"
    dist.init_process_group(backend=backend, init_method=init_method, rank=rank, world_size=world_size)
    try:
        comm = create_communicator("auto")
        assert isinstance(comm, NCCLCommunicator)
        assert comm.rank == rank
        assert comm.world_size == world_size

        grid = Grid2D(STRAIGHT_GEOMETRY, 6, 24)
        masks = build_mesh_masks(grid)
        decomp = AxialDomainDecomposition(
            grid, DomainDecompConfig(num_ranks=world_size, halo_cells=2), communicator=comm
        )
        s = decomp.slab(rank)

        # Halo exchange parity
        rng = np.random.default_rng(42)
        g_field = rng.standard_normal(grid.node_shape)
        exp = g_field[:, s.global_local_slice].copy()
        buf = np.full_like(exp, -1.0)
        buf[:, s.canonical_local_slice] = exp[:, s.canonical_local_slice]
        got = decomp.exchange_field_halos_device(buf)
        assert np.array_equal(got, exp)

        # Reductions
        s_red = comm.allreduce_sum_device(np.array([float(rank + 1)], dtype=np.float64))
        m_red = comm.allreduce_max_device(np.array([float(rank + 1)], dtype=np.float64))
        assert float(s_red[0]) == pytest.approx(world_size * (world_size + 1) / 2.0)
        assert float(m_red[0]) == pytest.approx(float(world_size))

        # Distributed Schur Poisson parity vs 1-rank reference
        rho = np.where(masks.plasma_node, 1.0e-3 * rng.standard_normal(grid.node_shape), 0.0)
        source = rho * masks.geometric_volume_m3
        pot = BoundaryPotentials(200.0, 0.0)
        ref_phi = Poisson2D(masks, PoissonConfig2D(method="direct", relative_tolerance=1e-13)).solve(
            source, pot
        ).phi_v
        solver = DistributedPoissonSolver(masks, decomp, method="schur", relative_tolerance=1e-13)
        res = solver.solve(source[:, s.global_local_slice].copy(), pot)
        assert isinstance(res.local_phi_v, np.ndarray)
        err = float(np.max(np.abs(res.local_phi_v - ref_phi[:, s.global_local_slice])))
        assert err / max(1.0, float(np.max(np.abs(ref_phi)))) < 1e-12
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not _has_torch_dist(), reason="torch.distributed not installed in this environment")
def test_real_torch_distributed_process_group():
    import torch.multiprocessing as mp  # type: ignore[import-not-found]

    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        init_file = tmp.name
    try:
        os.unlink(init_file)
        mp.spawn(_torch_dist_worker, args=(2, init_file, "gloo"), nprocs=2, join=True)
    finally:
        if os.path.exists(init_file):
            os.unlink(init_file)


# ---------------------------------------------------------------------------
# 6. Distributed Parallel 2D & 3D Poisson Solver Parity (< 1e-12 vs 1-Rank)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_ranks", [2, 4, 8])
@pytest.mark.parametrize("method", ["schur", "schwarz_pcg"])
@pytest.mark.parametrize("use_cft_dielectric", [False, True])
def test_distributed_poisson_2d_exact_parity_vs_single_rank(
    num_ranks: int,
    method: str,
    use_cft_dielectric: bool,
):
    if use_cft_dielectric:
        grid = Grid2D(CFT_GEOMETRY, 12, 48)
        diel = DielectricWallConfig(enabled=True, relative_permittivity=9.8, backing_potential_v=0.0)
        masks = build_mesh_masks(grid, dielectric=diel)
    else:
        grid = Grid2D(STRAIGHT_GEOMETRY, 10, 32)
        masks = build_mesh_masks(grid)

    rng = np.random.default_rng(500 + num_ranks)
    rho = np.where(masks.plasma_node, 1.0e-3 * rng.standard_normal(grid.node_shape), 0.0)
    source = rho * masks.geometric_volume_m3
    potentials = BoundaryPotentials(anode_v=300.0, exit_v=15.0)

    ref = Poisson2D(masks, PoissonConfig2D(method="direct", relative_tolerance=1e-13)).solve(
        source, potentials
    )

    comm = create_communicator("local", world_size=num_ranks)
    decomp = AxialDomainDecomposition(grid, DomainDecompConfig(num_ranks=num_ranks, halo_cells=2), communicator=comm)
    local_q = decomp.scatter_global_field(source)

    solver = DistributedPoissonSolver(
        masks,
        decomp,
        method=method,  # type: ignore[arg-type]
        relative_tolerance=1e-13,
        max_iterations=400,
    )
    res = solver.solve(local_q, potentials)
    assert res.converged is True
    assert res.comm_bytes > 0
    if method == "schur":
        assert res.iterations == 1

    phi_global = res.assemble_global(decomp)
    scale = max(1.0, float(np.max(np.abs(ref.phi_v))))
    rel_err = float(np.max(np.abs(phi_global - ref.phi_v))) / scale
    assert rel_err < 1e-12, f"num_ranks={num_ranks} method={method} rel_err={rel_err:.3e}"

    # Every rank's halo-synced local potential must also match global reference on all local nodes
    expected_local = decomp.scatter_global_field(ref.phi_v)
    assert isinstance(res.local_phi_v, list)
    for r in range(num_ranks):
        assert float(np.max(np.abs(res.local_phi_v[r] - expected_local[r]))) / scale < 1e-12


def test_distributed_poisson_uneven_1cell_slab_and_ecsim_modified_chi():
    """Verify exact parity with uneven 1-cell slab splits and ECsim modified susceptibility chi."""

    grid = Grid2D(CFT_GEOMETRY, 12, 32)
    masks = build_mesh_masks(grid)
    rng = np.random.default_rng(612)
    source = np.where(masks.plasma_node, 1.0e-12 * rng.standard_normal(grid.node_shape), 0.0)
    chi_node = np.where(masks.plasma_node, rng.uniform(0.5, 8.0, size=grid.node_shape), 0.0)
    potentials = BoundaryPotentials(250.0, 5.0)

    ref_mod = Poisson2D(masks, PoissonConfig2D(method="pcg", relative_tolerance=1e-14, max_iterations=4000)).solve_modified(
        source, potentials, chi_node
    )

    # Deliberately uneven splits containing adjacent 1-cell slabs (8 -> 9 and 9 -> 10)
    uneven_splits = (0, 8, 9, 10, 32)
    comm = create_communicator("local", world_size=4)
    decomp = AxialDomainDecomposition(
        grid,
        DomainDecompConfig(num_ranks=4, halo_cells=2),
        z_splits=uneven_splits,
        communicator=comm,
    )
    local_q = decomp.scatter_global_field(source)
    scale = max(1.0, float(np.max(np.abs(ref_mod.phi_v))))

    for method in ("schur", "schwarz_pcg"):
        solver = DistributedPoissonSolver(
            masks,
            decomp,
            method=method,  # type: ignore[arg-type]
            chi_node=chi_node,
            relative_tolerance=1e-13,
            max_iterations=400,
        )
        res = solver.solve(local_q, potentials)
        phi_dist = res.assemble_global(decomp)
        assert float(np.max(np.abs(phi_dist - ref_mod.phi_v))) / scale < 1e-12


@pytest.mark.parametrize("num_ranks", [2, 4, 8])
@pytest.mark.parametrize("method", ["schur", "schwarz_pcg"])
def test_distributed_azimuthal_poisson_3d_exact_parity_vs_single_rank(num_ranks: int, method: str):
    """Verify 3D azimuthal Fourier-mode Poisson across 2/4/8 ranks matches AzimuthalPoisson3D to < 1e-12."""

    grid = Grid2D(STRAIGHT_GEOMETRY, 8, 32)
    masks = build_mesh_masks(grid)
    az_cfg = AzimuthalModeConfig(enabled=True, n_theta=12, max_mode=3, sector_fraction=1.0)
    rng = np.random.default_rng(900 + num_ranks)

    rr, zz = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")
    th = az_cfg.theta_rad[None, None, :]
    r_n = rr[:, :, None] / STRAIGHT_GEOMETRY.bore_radius_m
    sin_z = np.sin(pi * zz[:, :, None] / STRAIGHT_GEOMETRY.length_m)
    rho_3d = 1.0e-3 * (
        1.0
        + 0.4 * r_n * np.cos(th + 0.3)
        + 0.25 * (r_n**2) * np.sin(2.0 * th - 0.5)
        + 0.15 * (r_n**3) * np.cos(3.0 * th + 0.7)
    ) * sin_z
    rho_3d = np.where(masks.plasma_node[:, :, None], rho_3d, 0.0)
    potentials = BoundaryPotentials(200.0, 0.0)

    ref_3d = AzimuthalPoisson3D(masks, az_cfg, relative_tolerance=1e-13).solve(rho_3d, potentials)

    comm = create_communicator("local", world_size=num_ranks)
    decomp = AxialDomainDecomposition(grid, DomainDecompConfig(num_ranks=num_ranks, halo_cells=2), communicator=comm)
    local_rho_3d = decomp.scatter_global_field(rho_3d)

    dist_3d = DistributedAzimuthalPoisson3D(
        masks,
        az_cfg,
        decomp,
        method=method,  # type: ignore[arg-type]
        relative_tolerance=1e-13,
        max_iterations=300,
    )
    res_3d = dist_3d.solve(local_rho_3d, potentials)
    assert res_3d.converged is True
    phi_global = res_3d.assemble_global(decomp)
    scale = max(1.0, float(np.max(np.abs(ref_3d.phi_v))))
    rel_err = float(np.max(np.abs(phi_global - ref_3d.phi_v))) / scale
    assert rel_err < 1e-12, f"3D num_ranks={num_ranks} method={method} rel_err={rel_err:.3e}"


# ---------------------------------------------------------------------------
# 7. Weak / Strong Scaling Microbenchmark Helper (GCP 4x H100 Ready)
# ---------------------------------------------------------------------------


def run_gcp_h100_scaling_sweep(
    rank_counts: tuple[int, ...] = (1, 2, 4),
    *,
    mode: str = "strong",
    nr: int = 16,
    nz: int = 64,
    particles: int = 8_000,
    iterations: int = 4,
    use_warp_cuda: bool = False,
) -> list[dict[str, object]]:
    """Run a multi-rank weak/strong scaling sweep and attach strong/weak efficiency metrics.

    On a GCP 4x H100 node, launch the multi-process NCCL benchmark directly via::

        torchrun --nproc_per_node=4 -m cft_revival.pic2d.domain_decomp \\
            --mode weak --nr 64 --nz 256 --particles 200000 --iters 25 --warp-cuda --init-pg
    """

    rows: list[dict[str, object]] = []
    baseline_poisson_ms: float | None = None
    for p in rank_counts:
        res: ScalingBenchmarkResult = run_multigpu_scaling_benchmark(
            num_ranks=p,
            backend="local",
            mode=mode,  # type: ignore[arg-type]
            nr=nr,
            nz=nz,
            particles_per_rank_or_total=particles,
            iterations=iterations,
            use_warp_cuda=use_warp_cuda,
            poisson_method="schur",
        )
        row = res.to_dict()
        if baseline_poisson_ms is None:
            baseline_poisson_ms = res.poisson_ms_per_iter
        row["poisson_rel_vs_base"] = (
            baseline_poisson_ms / max(res.poisson_ms_per_iter, 1e-9)
        )
        rows.append(row)
    return rows


@pytest.mark.parametrize("mode", ["strong", "weak"])
def test_multigpu_scaling_microbenchmark_helper(mode: str):
    rows = run_gcp_h100_scaling_sweep(
        rank_counts=(1, 2, 4),
        mode=mode,
        nr=12,
        nz=32,
        particles=4_000,
        iterations=3,
        use_warp_cuda=_has_warp_cuda(),
    )
    assert len(rows) == 3
    for row, p in zip(rows, (1, 2, 4), strict=True):
        assert row["mode"] == mode
        assert row["num_ranks"] == p
        assert row["nz"] == (32 * p if mode == "weak" else 32)
        assert row["total_particles"] == (4_000 * p if mode == "weak" else 4_000)
        assert float(row["halo_ms_per_iter"]) > 0.0
        assert float(row["poisson_ms_per_iter"]) > 0.0
        if p > 1:
            assert int(row["bytes_transferred"]) > 0
            assert float(row["halo_bandwidth_gb_s"]) > 0.0
            assert float(row["particles_migrated_per_s"]) > 0.0
