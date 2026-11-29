"""Warp-native geometric multigrid Poisson solve (``poisson.method = "device-mg"``).

Device counterpart of ``poisson_mg.MultigridPoisson2D``: the same hierarchy (built once
on the host by ``poisson_mg.build_hierarchy``), the same V(nu1, nu2) cycles of damped
Jacobi, the same operator-dependent transfers and dense coarsest solve, as a sequence of
per-node kernels with no host synchronisation on the fixed-cycle path so the whole solve
is captured inside the step graph exactly like ``WarpBlockThomas.solve_sequence``.

Interface: a drop-in for ``WarpBlockThomas`` (``bind`` / ``solve_sequence`` / ``solve`` /
``queue_residual_check`` / ``verify`` / ``bound_inputs`` / ``host_memory_bytes``), so the
backend selects it with one branch and everything downstream (graph capture, the
residual check at every host sync, checkpoint binding) is unchanged.

Launch reductions (all exact, race-free, preserving float64 agreement):
* Buffer ping-ponging across pre-smoothing, restriction, prolongation, post-smoothing,
  V-cycles, residual verification and Dirichlet output eliminates every ``mg_copy_kernel``
  launch for all ``(pre, post)`` sweep counts.
* Fused prolongation + first post-smoothing sweep (``mg_prolong_jacobi_kernel``) evaluates
  ``x_in[m] + P(x_coarse)[m]`` on the fly from read-only ``x_in`` and ``x_coarse``,
  writing into the alternate buffer with zero race conditions and no cross-block barrier.
* Fused restriction + zero-start first pre-smoothing sweep on intermediate coarse levels
  (``mg_restrict_kernel`` writes ``x_coarse[c] = omega * inv_diag[c] * b_coarse[c]``
  directly when ``pre >= 1`` and the child level is not the coarsest dense level).
* Fused setup (``mg_prepare_kernel`` combines source assembly and warm-start init) and
  fused residual norm + worst-ratio tracking (``mg_residual_norm2_stride_kernel`` and
  ``mg_final_sum_track_kernel``), while continuing to invoke the backend's independent
  ``matvec_kernel`` for true mesh-conductance residual verification.
* Coalesced coarsest dense solve stores ``G^T`` so warp threads read contiguous float64
  elements while broadcasting ``b[gather[k]]`` in the exact same ``k = 0 .. na - 1``
  deterministic summation order.

Optional bounded residual-controlled V-cycle batching (``config.mg_batch_cycles``):
* When ``mg_batch_cycles`` is ``None`` (default), both ``solve`` and ``solve_sequence``
  execute the fixed ``mg_cycles`` V-cycle sequence.
* When ``mg_batch_cycles`` is set, the direct Warp path ``solve`` runs batches of
  ``mg_batch_cycles`` V-cycles (capped at ``mg_cycles``), evaluates the independent true
  residual after each batch, stops early once ``|r| <= max(abs_tol, rel_tol * |rhs|)``,
  and fails closed with ``PIC2DConvergenceError`` if ``mg_cycles`` cycles do not meet the
  contract.
* Graph-captured ``solve_sequence`` keeps the fixed ``mg_cycles`` topology: Warp 1.14
  exposes ``wp.capture_while`` / ``wp.capture_if`` conditional graph nodes only on
  CUDA Toolkit & Driver >= 12.4 (``wp.is_conditional_graph_supported()``), which is
  unavailable on CPU and older CUDA drivers; keeping ``solve_sequence`` fixed-topology
  avoids driver-dependent conditional capture while enforcing the exact same true residual
  contract via ``SLOT_WORST`` and ``verify``.

Stencil storage per level (float64, flat over the ``ni x nj`` node grid; symmetric
9-point operator, four "forward" couplings per node + the diagonal):
``a_e[n]`` couples ``(i, j) - (i, j+1)``, ``a_n[n]`` couples ``(i, j) - (i+1, j)``,
``a_ne[n]`` couples ``(i, j) - (i+1, j+1)``, ``a_nw[n]`` couples ``(i, j) - (i+1, j-1)``;
the backward couplings are read from the neighbour's forward entries.
"""

from __future__ import annotations

from math import isfinite, sqrt
from typing import Any

import numpy as np

from .mesh import MeshMasks
from .models import PIC2DConvergenceError, PIC2DDeviceError
from .poisson import apply_operator, boundary_potential_array
from .poisson_mg import DIAGONAL_SLOT, MGHierarchy, MGLevel, build_hierarchy
from .warp_backend import (
    REDUCTION_GROUP,
    REDUCTION_THREADS,
    apply_dirichlet_kernel,
    dot_stride_kernel,
    final_sum_kernel,
    matvec_kernel,
    reduce_stage_kernel,
)

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

# scalar slots (shared layout with the block-Thomas solver: 5 = |r|^2, 6 = |rhs|^2)
SLOT_RR = 5
SLOT_RHS2 = 6
SLOT_WORST = 7      # running maximum of the contract ratio over the sync interval

if wp is not None:
    F64 = wp.float64

    @wp.func
    def mg_apply_at(
        n: int, i: int, j: int, ni: int, nj: int,
        x: wp.array(dtype=F64), diag: wp.array(dtype=F64),
        a_e: wp.array(dtype=F64), a_n: wp.array(dtype=F64), a_ne: wp.array(dtype=F64), a_nw: wp.array(dtype=F64),
    ) -> F64:
        """``(A x)[n]`` for the symmetric compact 9-point stencil (couplings to missing nodes are zero)."""

        acc = diag[n] * x[n]
        if j + 1 < nj:
            acc += a_e[n] * x[n + 1]
        if j > 0:
            acc += a_e[n - 1] * x[n - 1]
        if i + 1 < ni:
            acc += a_n[n] * x[n + nj]
            if j + 1 < nj:
                acc += a_ne[n] * x[n + nj + 1]
            if j > 0:
                acc += a_nw[n] * x[n + nj - 1]
        if i > 0:
            acc += a_n[n - nj] * x[n - nj]
            if j > 0:
                acc += a_ne[n - nj - 1] * x[n - nj - 1]
            if j + 1 < nj:
                acc += a_nw[n - nj + 1] * x[n - nj + 1]
        return acc

    @wp.func
    def mg_prolong_at(
        m: int,
        x_in: wp.array(dtype=F64),
        x_coarse: wp.array(dtype=F64),
        p_idx: wp.array(dtype=wp.int32),
        p_w: wp.array(dtype=F64),
    ) -> F64:
        """``(x_in + P x_coarse)[m]`` evaluated from read-only inputs (inactive nodes stay zero)."""

        acc = F64(0.0)
        base = m * 4
        for a in range(4):
            c = p_idx[base + a]
            if c >= 0:
                acc += p_w[base + a] * x_coarse[c]
        return x_in[m] + acc

    @wp.kernel
    def mg_prepare_kernel(
        q_e: wp.array(dtype=F64), q_i: wp.array(dtype=F64), ratio: wp.array(dtype=F64),
        surface: wp.array(dtype=F64), offset: wp.array(dtype=F64), unknown: wp.array(dtype=wp.int32),
        phi: wp.array(dtype=F64), rhs: wp.array(dtype=F64), x: wp.array(dtype=F64),
    ):
        # fused source assembly and warm-start initialisation: rhs and previous potential on unknowns, zero elsewhere
        n = wp.tid()
        if unknown[n] == 0:
            rhs[n] = F64(0.0)
            x[n] = F64(0.0)
        else:
            rhs[n] = (q_e[n] + q_i[n]) * ratio[n] + surface[n] - offset[n]
            x[n] = phi[n]

    @wp.kernel
    def mg_jacobi_kernel(
        x_in: wp.array(dtype=F64), b: wp.array(dtype=F64), active: wp.array(dtype=wp.int32), ni: int, nj: int,
        diag: wp.array(dtype=F64), inv_diag: wp.array(dtype=F64),
        a_e: wp.array(dtype=F64), a_n: wp.array(dtype=F64), a_ne: wp.array(dtype=F64), a_nw: wp.array(dtype=F64),
        omega: F64, x_out: wp.array(dtype=F64),
    ):
        n = wp.tid()
        if active[n] == 0:
            x_out[n] = F64(0.0)
            return
        i = n / nj
        j = n - i * nj
        ax = mg_apply_at(n, i, j, ni, nj, x_in, diag, a_e, a_n, a_ne, a_nw)
        x_out[n] = x_in[n] + omega * inv_diag[n] * (b[n] - ax)

    @wp.kernel
    def mg_restrict_kernel(
        x: wp.array(dtype=F64), b: wp.array(dtype=F64), active: wp.array(dtype=wp.int32), ni: int, nj: int,
        diag: wp.array(dtype=F64),
        a_e: wp.array(dtype=F64), a_n: wp.array(dtype=F64), a_ne: wp.array(dtype=F64), a_nw: wp.array(dtype=F64),
        r_idx: wp.array(dtype=wp.int32), r_w: wp.array(dtype=F64),
        b_coarse: wp.array(dtype=F64), x_coarse: wp.array(dtype=F64),
        coarse_inv_diag: wp.array(dtype=F64), omega_init: F64,
    ):
        # b_c = P^T (b - A x) gathered over the (up to nine) fine children;
        # when omega_init > 0 (intermediate coarse level with pre >= 1), fuse the exact
        # zero-start first pre-smoothing Jacobi sweep x_c = omega * D_c^-1 * b_c (0 on inactive nodes).
        c = wp.tid()
        acc = F64(0.0)
        base = c * 9
        for k in range(9):
            f = r_idx[base + k]
            if f >= 0 and active[f] != 0:
                i = f / nj
                j = f - i * nj
                acc += r_w[base + k] * (b[f] - mg_apply_at(f, i, j, ni, nj, x, diag, a_e, a_n, a_ne, a_nw))
        b_coarse[c] = acc
        x_coarse[c] = omega_init * coarse_inv_diag[c] * acc

    @wp.kernel
    def mg_prolong_kernel(
        x_coarse: wp.array(dtype=F64), p_idx: wp.array(dtype=wp.int32), p_w: wp.array(dtype=F64), x: wp.array(dtype=F64),
    ):
        # x += P x_c (used when post_sweeps == 0; inactive fine nodes have no parents and stay zero)
        n = wp.tid()
        acc = F64(0.0)
        base = n * 4
        for a in range(4):
            c = p_idx[base + a]
            if c >= 0:
                acc += p_w[base + a] * x_coarse[c]
        x[n] = x[n] + acc

    @wp.kernel
    def mg_prolong_jacobi_kernel(
        x_in: wp.array(dtype=F64), x_coarse: wp.array(dtype=F64),
        p_idx: wp.array(dtype=wp.int32), p_w: wp.array(dtype=F64),
        b: wp.array(dtype=F64), active: wp.array(dtype=wp.int32), ni: int, nj: int,
        diag: wp.array(dtype=F64), inv_diag: wp.array(dtype=F64),
        a_e: wp.array(dtype=F64), a_n: wp.array(dtype=F64), a_ne: wp.array(dtype=F64), a_nw: wp.array(dtype=F64),
        omega: F64, x_out: wp.array(dtype=F64),
    ):
        # fused prolongation + first post-smoothing damped Jacobi sweep:
        # reads read-only x_in and x_coarse, evaluates x_prol[m] = x_in[m] + P(x_coarse)[m]
        # on the fly for the center and non-zero stencil neighbours, and writes to distinct x_out.
        n = wp.tid()
        if active[n] == 0:
            x_out[n] = F64(0.0)
            return
        i = n / nj
        j = n - i * nj
        xn = mg_prolong_at(n, x_in, x_coarse, p_idx, p_w)
        acc = diag[n] * xn
        if j + 1 < nj:
            ce = a_e[n]
            if ce != F64(0.0):
                acc += ce * mg_prolong_at(n + 1, x_in, x_coarse, p_idx, p_w)
        if j > 0:
            cw = a_e[n - 1]
            if cw != F64(0.0):
                acc += cw * mg_prolong_at(n - 1, x_in, x_coarse, p_idx, p_w)
        if i + 1 < ni:
            cn = a_n[n]
            if cn != F64(0.0):
                acc += cn * mg_prolong_at(n + nj, x_in, x_coarse, p_idx, p_w)
            if j + 1 < nj:
                cne = a_ne[n]
                if cne != F64(0.0):
                    acc += cne * mg_prolong_at(n + nj + 1, x_in, x_coarse, p_idx, p_w)
            if j > 0:
                cnw = a_nw[n]
                if cnw != F64(0.0):
                    acc += cnw * mg_prolong_at(n + nj - 1, x_in, x_coarse, p_idx, p_w)
        if i > 0:
            cs = a_n[n - nj]
            if cs != F64(0.0):
                acc += cs * mg_prolong_at(n - nj, x_in, x_coarse, p_idx, p_w)
            if j > 0:
                csw = a_ne[n - nj - 1]
                if csw != F64(0.0):
                    acc += csw * mg_prolong_at(n - nj - 1, x_in, x_coarse, p_idx, p_w)
            if j + 1 < nj:
                cse = a_nw[n - nj + 1]
                if cse != F64(0.0):
                    acc += cse * mg_prolong_at(n - nj + 1, x_in, x_coarse, p_idx, p_w)
        x_out[n] = xn + omega * inv_diag[n] * (b[n] - acc)

    @wp.kernel
    def mg_dense_kernel(
        g_t: wp.array(dtype=F64), gather: wp.array(dtype=wp.int32), na: int, b: wp.array(dtype=F64), x: wp.array(dtype=F64),
    ):
        # coarsest level: x[active] = G b[active] with G stored transposed (column-major)
        # so adjacent threads read contiguous g_t[k * na + a] while preserving the exact k = 0..na-1 summation order
        a = wp.tid()
        acc = F64(0.0)
        for k in range(na):
            acc += g_t[k * na + a] * b[gather[k]]
        x[gather[a]] = acc

    @wp.kernel
    def mg_residual_norm2_stride_kernel(
        rhs: wp.array(dtype=F64), ax: wp.array(dtype=F64), count: int, threads: int, partial: wp.array(dtype=F64),
    ):
        # deterministic strided stage-1 norm2 of r = rhs - ax (same summation order as dot_stride_kernel)
        k = wp.tid()
        acc = F64(0.0)
        n = k
        while n < count:
            rv = rhs[n] - ax[n]
            acc += rv * rv
            n += threads
        partial[k] = acc

    @wp.kernel
    def mg_track_kernel(scalars: wp.array(dtype=F64), abs2: F64, rel2: F64):
        # running maximum over the sync interval of |r|^2 / max(abs_tol^2, rel_tol^2 |rhs|^2)
        bound = wp.max(abs2, rel2 * scalars[SLOT_RHS2])
        rr = scalars[SLOT_RR]
        ratio = F64(0.0)
        if not (rr == rr) or not (bound == bound):
            ratio = F64(1.0e300)
        elif bound > F64(0.0):
            ratio = rr / bound
        elif rr > F64(0.0):
            ratio = F64(1.0e300)
        if ratio > scalars[SLOT_WORST]:
            scalars[SLOT_WORST] = ratio

    @wp.kernel
    def mg_final_sum_track_kernel(
        partial: wp.array(dtype=F64), count: int, scalars: wp.array(dtype=F64), abs2: F64, rel2: F64,
    ):
        # fused final reduction of |r|^2 into scalars[SLOT_RR] + worst contract ratio tracking
        rr = F64(0.0)
        for k in range(count):
            rr += partial[k]
        scalars[SLOT_RR] = rr
        bound = wp.max(abs2, rel2 * scalars[SLOT_RHS2])
        ratio = F64(0.0)
        if not (rr == rr) or not (bound == bound):
            ratio = F64(1.0e300)
        elif bound > F64(0.0):
            ratio = rr / bound
        elif rr > F64(0.0):
            ratio = F64(1.0e300)
        if ratio > scalars[SLOT_WORST]:
            scalars[SLOT_WORST] = ratio

    @wp.kernel
    def mg_reset_kernel(scalars: wp.array(dtype=F64)):
        scalars[SLOT_WORST] = F64(0.0)


class _DeviceLevel:
    """Device arrays of one hierarchy level."""

    __slots__ = ("ni", "nj", "count", "active", "diag", "inv_diag", "a_e", "a_n", "a_ne", "a_nw",
                 "x", "t", "b", "p_idx", "p_w", "r_idx", "r_w", "coarse_count")

    def __init__(self, level: MGLevel, device, x: Any = None, b: Any = None) -> None:
        f64 = lambda a: wp.array(np.ascontiguousarray(a, dtype=np.float64).ravel(), dtype=wp.float64, device=device)  # noqa: E731
        i32 = lambda a: wp.array(np.ascontiguousarray(a, dtype=np.int32).ravel(), dtype=wp.int32, device=device)  # noqa: E731
        self.ni, self.nj = level.ni, level.nj
        self.count = level.node_count
        coef = level.coef
        self.active = i32(level.active)
        self.diag = f64(coef[:, DIAGONAL_SLOT])
        self.inv_diag = f64(level.inv_diag)
        self.a_e = f64(coef[:, 5])
        self.a_n = f64(coef[:, 7])
        self.a_ne = f64(coef[:, 8])
        self.a_nw = f64(coef[:, 6])
        self.x = x if x is not None else wp.zeros(self.count, dtype=wp.float64, device=device)
        self.b = b if b is not None else wp.zeros(self.count, dtype=wp.float64, device=device)
        self.t = wp.zeros(self.count, dtype=wp.float64, device=device)
        if level.p_idx is not None:
            self.p_idx = i32(level.p_idx)
            self.p_w = f64(level.p_w)
            self.r_idx = i32(level.r_idx)
            self.r_w = f64(level.r_w)
            self.coarse_count = int(level.r_idx.shape[0])
        else:
            self.p_idx = self.p_w = self.r_idx = self.r_w = None
            self.coarse_count = 0

    @property
    def nbytes(self) -> int:
        total = 0
        for name in self.__slots__:
            value = getattr(self, name, None)
            if value is not None and hasattr(value, "capacity"):
                total += int(value.capacity)
        return total


class WarpPoissonMG:
    """Geometric multigrid on the device; interface of ``WarpBlockThomas``."""

    def __init__(self, masks: MeshMasks, potentials, config, device, *, use_graph: bool = True) -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is unavailable")
        self.masks = masks
        self.config = config
        self.device = device
        grid = masks.grid
        nr, nz = grid.cell_shape
        self.nr, self.nz = nr, nz
        self.node_count = int(np.prod(grid.node_shape))
        self.cycles = int(config.mg_cycles)
        self.batch_cycles: int | None = None if config.mg_batch_cycles is None else int(config.mg_batch_cycles)
        self.pre = int(config.mg_pre_sweeps)
        self.post = int(config.mg_post_sweeps)
        self.omega = float(config.mg_omega)
        self.hierarchy: MGHierarchy = build_hierarchy(masks, coarsest_max_unknowns=config.mg_coarsest_max_unknowns)
        dev = device
        f64 = lambda a: wp.array(np.ascontiguousarray(a, dtype=np.float64).ravel(), dtype=wp.float64, device=dev)  # noqa: E731
        i32 = lambda a: wp.array(np.ascontiguousarray(a, dtype=np.int32).ravel(), dtype=wp.int32, device=dev)  # noqa: E731
        zeros = lambda: wp.zeros(self.node_count, dtype=wp.float64, device=dev)  # noqa: E731
        # level 0 = the node mesh: the solve's unknown vector and right-hand side
        self.rhs, self.x, self.ax = (zeros() for _ in range(3))
        unknown = masks.unknown_node
        self.unknown = i32(unknown)
        self.cond_r = f64(masks.cond_r)
        self.cond_z = f64(masks.cond_z)
        boundary = boundary_potential_array(masks, potentials)
        offset = apply_operator(masks, boundary)
        offset[~unknown] = 0.0
        self.offset = f64(offset)
        self.boundary = f64(boundary)
        self.ratio = f64(masks.charge_to_source)
        self.levels: list[_DeviceLevel] = []
        for depth, level in enumerate(self.hierarchy.levels):
            if depth == 0:
                self.levels.append(_DeviceLevel(level, dev, x=self.x, b=self.rhs))
            else:
                self.levels.append(_DeviceLevel(level, dev))
        # store transposed G^T for coalesced warp loads in mg_dense_kernel (exact same k = 0..na-1 sum order)
        self.coarsest_inverse_t = f64(self.hierarchy.coarsest_inverse.T)
        self.coarsest_gather = i32(self.hierarchy.coarsest_active_index)
        self.coarsest_count = int(self.hierarchy.coarsest_active_index.size)
        # residual reductions (same deterministic pattern as the block-Thomas check)
        self.threads = int(min(REDUCTION_THREADS, max(64, self.node_count)))
        self.groups = (self.threads + REDUCTION_GROUP - 1) // REDUCTION_GROUP
        self.partial_a = wp.zeros(self.threads, dtype=wp.float64, device=dev)
        self.partial_b = wp.zeros(self.threads, dtype=wp.float64, device=dev)
        self.stage_a = wp.zeros(self.groups, dtype=wp.float64, device=dev)
        self.stage_b = wp.zeros(self.groups, dtype=wp.float64, device=dev)
        # scalars: [.., .., .., .., .., rr, rhs2, worst contract ratio]
        self.scalars = wp.zeros(8, dtype=wp.float64, device=dev)
        self.abs2 = float(config.absolute_tolerance) ** 2
        self.rel2 = float(config.relative_tolerance) ** 2
        self.use_graph = bool(use_graph) and device.is_cuda
        self.graph = None
        self.bound_inputs: tuple | None = None
        self.host_memory_bytes = int(self.hierarchy.coarsest_inverse.nbytes)
        self.last_worst_ratio = 0.0
        self.last_cycles_used = 0
        self.device_memory_bytes = int(
            sum(level.nbytes for level in self.levels)
            + self.coarsest_inverse_t.capacity + self.coarsest_gather.capacity
            + sum(a.capacity for a in (self.ax, self.unknown, self.cond_r, self.cond_z,
                                       self.offset, self.boundary, self.ratio))
        )
        self.v_cycle_launch_count = self._count_vcycle_launches()
        self.launches_per_solve = self._count_launches()

    # -- bookkeeping ----------------------------------------------------------------------------
    def _count_vcycle_launches(self) -> int:
        depth = len(self.levels)
        if depth == 1:
            return 1
        post_launches = self.post if self.post > 0 else 1
        level0 = self.pre + 1 + post_launches
        intermediate = max(0, self.pre - 1) + 1 + post_launches
        return level0 + (depth - 2) * intermediate + 1

    def _count_launches(self) -> int:
        # prepare (1), |rhs|^2 (3), cycles * v_cycle, residual check (matvec + res_norm2 + reduce + final_track = 4), Dirichlet (1)
        return 9 + self.cycles * self.v_cycle_launch_count

    def describe(self) -> dict[str, object]:
        record = self.hierarchy.to_dict()
        record.update({
            "method": "device-mg",
            "cycles": self.cycles,
            "batch_cycles": self.batch_cycles,
            "pre_sweeps": self.pre,
            "post_sweeps": self.post,
            "omega": self.omega,
            "smoother": "damped Jacobi",
            "v_cycle_launch_count": self.v_cycle_launch_count,
            "launches_per_solve": self.launches_per_solve,
            "last_cycles_used": self.last_cycles_used,
            "device_memory_bytes": self.device_memory_bytes,
            "host_memory_bytes": self.host_memory_bytes,
        })
        return record

    # -- device sequence ------------------------------------------------------------------------
    def _jacobi(self, level: _DeviceLevel, x_in, x_out) -> None:
        wp.launch(mg_jacobi_kernel, dim=level.count,
                  inputs=[x_in, level.b, level.active, level.ni, level.nj, level.diag, level.inv_diag,
                          level.a_e, level.a_n, level.a_ne, level.a_nw, self.omega, x_out],
                  device=self.device)

    def _vcycle(self, depth: int, cur, alt):
        """Run one V-cycle at ``depth`` starting from ``cur`` (alternate buffer ``alt``); return the active output buffer."""

        level = self.levels[depth]
        if depth == len(self.levels) - 1:
            wp.launch(mg_dense_kernel, dim=self.coarsest_count,
                      inputs=[self.coarsest_inverse_t, self.coarsest_gather, self.coarsest_count, level.b, level.x],
                      device=self.device)
            return level.x
        coarse = self.levels[depth + 1]
        # on intermediate levels (depth > 0), the first zero-start pre-sweep is already fused into parent's mg_restrict_kernel
        remaining_pre = self.pre if depth == 0 else max(0, self.pre - 1)
        for _ in range(remaining_pre):
            self._jacobi(level, cur, alt)
            cur, alt = alt, cur
        # fuse zero-start first pre-sweep into restrict whenever the child is an intermediate level and pre >= 1
        omega_init = self.omega if (depth + 1 < len(self.levels) - 1 and self.pre >= 1) else 0.0
        wp.launch(mg_restrict_kernel, dim=coarse.count,
                  inputs=[cur, level.b, level.active, level.ni, level.nj, level.diag,
                          level.a_e, level.a_n, level.a_ne, level.a_nw, level.r_idx, level.r_w,
                          coarse.b, coarse.x, coarse.inv_diag, omega_init],
                  device=self.device)
        x_coarse = self._vcycle(depth + 1, coarse.x, coarse.t)
        if self.post >= 1:
            wp.launch(mg_prolong_jacobi_kernel, dim=level.count,
                      inputs=[cur, x_coarse, level.p_idx, level.p_w,
                              level.b, level.active, level.ni, level.nj, level.diag, level.inv_diag,
                              level.a_e, level.a_n, level.a_ne, level.a_nw, self.omega, alt],
                      device=self.device)
            cur, alt = alt, cur
            for _ in range(self.post - 1):
                self._jacobi(level, cur, alt)
                cur, alt = alt, cur
        else:
            wp.launch(mg_prolong_kernel, dim=level.count, inputs=[x_coarse, level.p_idx, level.p_w, cur], device=self.device)
        return cur

    def _norm2(self, a, partial, stage, slot: int) -> None:
        n = self.node_count
        dev = self.device
        wp.launch(dot_stride_kernel, dim=self.threads, inputs=[a, a, n, self.threads, partial], device=dev)
        wp.launch(reduce_stage_kernel, dim=self.groups, inputs=[partial, self.threads, REDUCTION_GROUP, stage], device=dev)
        wp.launch(final_sum_kernel, dim=1, inputs=[stage, self.groups, self.scalars, slot], device=dev)

    def _compute_residual(self, x_vec) -> None:
        """Compute true ``|rhs - A x_vec|^2`` with backend ``matvec_kernel`` -> ``scalars[SLOT_RR]``."""

        n = self.node_count
        dev = self.device
        wp.launch(matvec_kernel, dim=n, inputs=[x_vec, self.unknown, self.cond_r, self.cond_z, self.nr, self.nz, self.ax], device=dev)
        wp.launch(mg_residual_norm2_stride_kernel, dim=self.threads,
                  inputs=[self.rhs, self.ax, n, self.threads, self.partial_a], device=dev)
        wp.launch(reduce_stage_kernel, dim=self.groups, inputs=[self.partial_a, self.threads, REDUCTION_GROUP, self.stage_a], device=dev)
        wp.launch(final_sum_kernel, dim=1, inputs=[self.stage_a, self.groups, self.scalars, SLOT_RR], device=dev)

    def _residual_check(self, x_vec) -> None:
        """True residual of ``x_vec`` with the mesh conductances -> scalars[5]; contract ratio -> running max."""

        n = self.node_count
        dev = self.device
        wp.launch(matvec_kernel, dim=n, inputs=[x_vec, self.unknown, self.cond_r, self.cond_z, self.nr, self.nz, self.ax], device=dev)
        wp.launch(mg_residual_norm2_stride_kernel, dim=self.threads,
                  inputs=[self.rhs, self.ax, n, self.threads, self.partial_a], device=dev)
        wp.launch(reduce_stage_kernel, dim=self.groups, inputs=[self.partial_a, self.threads, REDUCTION_GROUP, self.stage_a], device=dev)
        wp.launch(mg_final_sum_track_kernel, dim=1,
                  inputs=[self.stage_a, self.groups, self.scalars, self.abs2, self.rel2], device=dev)

    def _solve_sequence(self, q_e, q_i, surface, phi_out) -> None:
        n = self.node_count
        dev = self.device
        level0 = self.levels[0]
        wp.launch(mg_prepare_kernel, dim=n,
                  inputs=[q_e, q_i, self.ratio, surface, self.offset, self.unknown, phi_out, self.rhs, level0.x],
                  device=dev)
        self._norm2(self.rhs, self.partial_b, self.stage_b, SLOT_RHS2)
        cur, alt = level0.x, level0.t
        for _ in range(self.cycles):
            cur = self._vcycle(0, cur, alt)
            alt = level0.t if cur is level0.x else level0.x
        self._residual_check(cur)
        wp.launch(apply_dirichlet_kernel, dim=n, inputs=[cur, self.boundary, self.unknown, phi_out], device=dev)
        self.last_cycles_used = self.cycles

    def _solve_batched(self, q_e, q_i, surface, phi_out) -> tuple[int, float, float]:
        """Bounded residual-controlled V-cycle batching for the direct (uncaptured) Warp path."""

        assert self.batch_cycles is not None
        n = self.node_count
        dev = self.device
        level0 = self.levels[0]
        wp.launch(mg_prepare_kernel, dim=n,
                  inputs=[q_e, q_i, self.ratio, surface, self.offset, self.unknown, phi_out, self.rhs, level0.x],
                  device=dev)
        self._norm2(self.rhs, self.partial_b, self.stage_b, SLOT_RHS2)
        cur, alt = level0.x, level0.t
        cycles_used = 0
        true_residual = float("nan")
        tolerance = float("nan")
        while cycles_used < self.cycles:
            step_batch = min(self.batch_cycles, self.cycles - cycles_used)
            for _ in range(step_batch):
                cur = self._vcycle(0, cur, alt)
                alt = level0.t if cur is level0.x else level0.x
            cycles_used += step_batch
            self._compute_residual(cur)
            scalars = self.scalars.numpy()
            rr = float(scalars[SLOT_RR])
            rhs2 = float(scalars[SLOT_RHS2])
            true_residual = sqrt(max(rr, 0.0)) if isfinite(rr) else float("nan")
            rhs_norm = sqrt(max(rhs2, 0.0)) if isfinite(rhs2) else float("nan")
            tolerance = max(self.config.absolute_tolerance, self.config.relative_tolerance * rhs_norm)
            if isfinite(true_residual) and isfinite(tolerance) and true_residual <= tolerance:
                break
        wp.launch(mg_track_kernel, dim=1, inputs=[self.scalars, self.abs2, self.rel2], device=dev)
        wp.launch(apply_dirichlet_kernel, dim=n, inputs=[cur, self.boundary, self.unknown, phi_out], device=dev)
        self.last_cycles_used = cycles_used
        if not isfinite(true_residual) or not isfinite(tolerance) or true_residual > tolerance:
            raise PIC2DConvergenceError(
                f"batched multigrid solve failed its residual contract: true residual {true_residual:.3e} > "
                f"{tolerance:.3e} after {cycles_used}/{self.cycles} V({self.pre},{self.post}) cycles "
                f"(batch_cycles={self.batch_cycles}); increase mg_cycles and resume from the last checkpoint"
            )
        return cycles_used, true_residual, tolerance

    # -- WarpBlockThomas interface ----------------------------------------------------------------
    def bind(self, q_e, q_i, surface, phi_out) -> None:
        """Fix the input/output arrays; load the kernels; capture the fixed-cycle solve as one graph."""

        self.bound_inputs = (q_e, q_i, surface, phi_out)
        self.graph = None
        self._solve_sequence(q_e, q_i, surface, phi_out)   # loads the module before any capture
        wp.synchronize_device(self.device)
        wp.launch(mg_reset_kernel, dim=1, inputs=[self.scalars], device=self.device)
        # Adaptive batching relies on host-side batch stopping in solve(); only capture a standalone
        # graph in fixed-cycle mode so solve() does not silently bypass mg_batch_cycles.
        if self.use_graph and self.batch_cycles is None:
            with wp.ScopedCapture(device=self.device) as capture:
                self._solve_sequence(q_e, q_i, surface, phi_out)
            self.graph = capture.graph

    def solve_sequence(self, q_e, q_i, surface, phi_out) -> None:
        """Fixed-topology launch sequence for capture inside an enclosing step graph.

        Note: Warp 1.14's conditional graph nodes (``wp.capture_while`` / ``wp.capture_if``)
        require CUDA Toolkit & Driver >= 12.4 and are not available on CPU or older CUDA
        drivers. Graph-captured step execution therefore always runs the fixed ``mg_cycles``
        sequence (verified by ``SLOT_WORST`` / ``verify``), while uncaptured ``solve`` uses
        bounded residual-controlled batching when ``mg_batch_cycles`` is configured.
        """

        self._solve_sequence(q_e, q_i, surface, phi_out)

    def solve(self, q_e, q_i, surface, phi_out) -> tuple[int, float, float]:
        if self.batch_cycles is not None:
            return self._solve_batched(q_e, q_i, surface, phi_out)
        if self.graph is not None and self.bound_inputs is not None and all(a is b for a, b in zip(self.bound_inputs, (q_e, q_i, surface, phi_out))):
            wp.capture_launch(self.graph)
            self.last_cycles_used = self.cycles
        else:
            self._solve_sequence(q_e, q_i, surface, phi_out)
        return self.cycles, float("nan"), float("nan")

    def queue_residual_check(self) -> None:
        """No-op: every solve already queues its true residual and the interval maximum (read by ``verify``)."""

    def verify(self) -> tuple[float, float]:
        """Read the last true residual and the interval's worst contract ratio; raise if any step missed the contract."""

        scalars = self.scalars.numpy()
        true_residual = sqrt(max(float(scalars[SLOT_RR]), 0.0))
        rhs_norm = sqrt(max(float(scalars[SLOT_RHS2]), 0.0))
        worst = float(scalars[SLOT_WORST])
        tolerance = max(self.config.absolute_tolerance, self.config.relative_tolerance * rhs_norm)
        self.last_worst_ratio = worst
        if not isfinite(true_residual) or true_residual > tolerance or not isfinite(worst) or worst > 1.0:
            raise PIC2DConvergenceError(
                f"fixed-cycle multigrid solve failed its residual contract: last true residual {true_residual:.3e} > "
                f"{tolerance:.3e} or worst |r|^2/bound^2 over the interval {worst:.3e} > 1 "
                f"({self.cycles} V({self.pre},{self.post}) cycles); increase mg_cycles and resume from the last checkpoint"
            )
        wp.launch(mg_reset_kernel, dim=1, inputs=[self.scalars], device=self.device)
        return true_residual, tolerance


__all__ = ["SLOT_RHS2", "SLOT_RR", "SLOT_WORST", "WarpPoissonMG"]
