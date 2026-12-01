"""Mixed-precision FP32-smoothed / FP64-defect-corrected variable-coefficient geometric multigrid.

Designed for semi-implicit ECsim / modified-Poisson solves where edge conductances
``(cond_r_eff, cond_z_eff)`` vary strongly in space (e.g. electron susceptibility
``chi(r, z) in [0, 50+]``) and change every time step.

Architecture
------------
* **Hierarchy reuse:** Coarsening geometry (vertex-centred coarsening via
  ``poisson_mg.build_hierarchy``), level active masks, neighbour topology and
  operator-dependent transfer sparsity ``(p_idx, r_idx)`` are constructed once
  from ``MeshMasks``.
* **Fast variable-coefficient updates:** When ``(cond_r_eff, cond_z_eff)``
  change, level-0 conductances are normalized by ``op_scale = max(diag_0)`` so
  that all FP32 stencil entries sit at O(1) (preventing FP32 underflow on SI
  capacitances ``~1e-14 F``), coarse 9-point Galerkin operators
  ``A_c = P^T A P`` are refreshed on every level, and the tiny coarsest active
  operator (a few hundred unknowns) is inverted densely.
* **FP32 V-cycle preconditioner:** Pre- and post-smoothing use symmetric
  Red-Black Gauss-Seidel on the 5-point finest level and symmetric 4-color
  Gauss-Seidel on the 9-point coarse levels (or damped Jacobi when selected),
  executing strictly in ``float32`` with per-call residual normalization
  ``r_scale = max(|r|)`` so FP32 never underflows even near ``1e-25 C``.
* **FP64 defect correction / Flexible PCG:** Outer residuals, matrix-vector
  products ``apply_operator_conductances`` and solution updates execute in
  ``float64``, converging to FP64 true residual ``<= 1e-10 * |rhs|`` in
  typically 3-10 V-cycles even for strongly varying ``chi(r, z) in [0, 50]``.

Both a NumPy CPU reference (``MixedPrecisionECsimMG``) and a Warp GPU/CPU
implementation (``WarpECsimMG``) share the same ``solve(rhs_f64, cond_r_eff,
cond_z_eff, initial_phi=...)`` API.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Any, Literal

import numpy as np

from .mesh import MeshMasks
from .models import (
    BoundaryPotentials,
    PIC2DConvergenceError,
    PIC2DDeviceError,
    PIC2DValidationError,
)
from .poisson import (
    PoissonDiagnostics2D,
    PoissonResult2D,
    apply_operator_conductances,
    boundary_potential_array,
    modified_conductances,
)
from .poisson_mg import (
    DIAGONAL_SLOT,
    MGHierarchy,
    MGLevel,
    build_hierarchy,
    build_prolongation,
    build_restriction,
    galerkin_coarse_operator,
    neighbour_table,
)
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


@dataclass(frozen=True, slots=True)
class ECsimMGConfig:
    """Configuration for mixed-precision FP32-MG / FP64-defect ECsim Poisson solves."""

    relative_tolerance: float = 1.0e-10
    absolute_tolerance: float = 0.0
    max_iterations: int = 50
    pre_sweeps: int = 2
    post_sweeps: int = 2
    smoother: Literal["rbgs", "jacobi"] = "rbgs"
    jacobi_omega: float = 0.8
    gs_omega: float = 1.0
    coarsest_max_unknowns: int = 512
    solver_mode: Literal["fcg", "defect_correction"] = "fcg"
    fcg_window: int = 8
    update_transfers: bool = False

    def __post_init__(self) -> None:
        if not isfinite(self.relative_tolerance) or self.relative_tolerance <= 0.0:
            raise PIC2DValidationError("relative_tolerance must be finite and positive")
        if not isfinite(self.absolute_tolerance) or self.absolute_tolerance < 0.0:
            raise PIC2DValidationError("absolute_tolerance must be finite and non-negative")
        if self.max_iterations < 1:
            raise PIC2DValidationError("max_iterations must be >= 1")
        if self.pre_sweeps < 0 or self.post_sweeps < 0 or (self.pre_sweeps + self.post_sweeps) == 0:
            raise PIC2DValidationError("pre_sweeps + post_sweeps must be >= 1")
        if self.smoother not in ("rbgs", "jacobi"):
            raise PIC2DValidationError("smoother must be 'rbgs' or 'jacobi'")
        if not (0.0 < self.jacobi_omega <= 1.0):
            raise PIC2DValidationError("jacobi_omega must lie in (0, 1]")
        if not (0.0 < self.gs_omega < 2.0):
            raise PIC2DValidationError("gs_omega must lie in (0, 2)")
        if self.coarsest_max_unknowns < 1:
            raise PIC2DValidationError("coarsest_max_unknowns must be >= 1")
        if self.solver_mode not in ("fcg", "defect_correction"):
            raise PIC2DValidationError("solver_mode must be 'fcg' or 'defect_correction'")
        if self.fcg_window < 1:
            raise PIC2DValidationError("fcg_window must be >= 1")


_DEFAULT_MG_CONFIG = ECsimMGConfig()


def _level0_stencil_from_conductances(
    unknown: np.ndarray,
    cond_r: np.ndarray,
    cond_z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build normalized 9-slot level-0 stencil ``(coef_scaled, diag_f64, op_scale)``."""

    ni, nj = unknown.shape
    diag = np.zeros((ni, nj), dtype=np.float64)
    diag[:-1, :] += cond_r
    diag[1:, :] += cond_r
    diag[:, :-1] += cond_z
    diag[:, 1:] += cond_z

    u_diag = diag[unknown]
    if u_diag.size == 0 or not np.all(u_diag > 0.0) or not np.isfinite(u_diag).all():
        raise PIC2DValidationError("effective Poisson diagonal must be finite and positive on unknowns")
    op_scale = float(u_diag.max())
    inv_scale = 1.0 / op_scale

    coef = np.zeros((ni, nj, 9), dtype=np.float64)
    coef[..., DIAGONAL_SLOT] = np.where(unknown, diag * inv_scale, 0.0)
    both_z = unknown[:, :-1] & unknown[:, 1:]
    east = np.where(both_z, -cond_z * inv_scale, 0.0)
    coef[:, :-1, 5] = east
    coef[:, 1:, 3] = east
    both_r = unknown[:-1, :] & unknown[1:, :]
    north = np.where(both_r, -cond_r * inv_scale, 0.0)
    coef[:-1, :, 7] = north
    coef[1:, :, 1] = north
    return coef.reshape(ni * nj, 9), diag, op_scale


def _invert_coarsest(level_active: np.ndarray, level_nbr: np.ndarray, level_coef: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Assemble and invert the small coarsest-level active operator in float64."""

    active_index = np.flatnonzero(level_active)
    na = active_index.size
    position = np.full(level_active.size, -1, dtype=np.int64)
    position[active_index] = np.arange(na)
    matrix = np.zeros((na, na), dtype=np.float64)
    for k in range(9):
        target = level_nbr[active_index, k]
        value = level_coef[active_index, k]
        ok = (target >= 0) & (value != 0.0)
        rows = np.arange(na)[ok]
        cols = position[target[ok]]
        matrix[rows, cols] += value[ok]
    inverse = np.linalg.inv(matrix)
    if not np.isfinite(inverse).all():
        raise PIC2DConvergenceError("coarsest ECsim multigrid operator is singular")
    return active_index, inverse


class _CPULevelF32:
    """FP32 stencil, transfer and colour-mask storage for one multigrid level."""

    __slots__ = (
        "a_e",
        "a_n",
        "a_ne",
        "a_nw",
        "active",
        "active_2d",
        "c4_masks",
        "coef",
        "diag",
        "inv_diag",
        "is_5pt",
        "nbr",
        "ni",
        "nj",
        "p_idx",
        "p_w",
        "r_idx",
        "r_w",
        "rb_masks",
    )

    def __init__(self, level: MGLevel, is_5pt: bool) -> None:
        self.ni = level.ni
        self.nj = level.nj
        self.active = level.active
        self.active_2d = level.active.reshape(level.ni, level.nj)
        self.is_5pt = is_5pt
        self.nbr = level.nbr
        self.p_idx = level.p_idx
        self.p_w = None if level.p_w is None else np.ascontiguousarray(level.p_w, dtype=np.float32)
        self.r_idx = level.r_idx
        self.r_w = None if level.r_w is None else np.ascontiguousarray(level.r_w, dtype=np.float32)

        ii, jj = np.meshgrid(np.arange(level.ni), np.arange(level.nj), indexing="ij")
        self.rb_masks = (
            self.active_2d & (((ii + jj) & 1) == 0),
            self.active_2d & (((ii + jj) & 1) == 1),
        )
        self.c4_masks = tuple(
            self.active_2d & ((((ii & 1) * 2) + (jj & 1)) == color) for color in range(4)
        )

        self.diag = np.zeros((level.ni, level.nj), dtype=np.float32)
        self.inv_diag = np.zeros((level.ni, level.nj), dtype=np.float32)
        self.a_e = np.zeros((level.ni, level.nj), dtype=np.float32)
        self.a_n = np.zeros((level.ni, level.nj), dtype=np.float32)
        self.a_ne = np.zeros((level.ni, level.nj), dtype=np.float32)
        self.a_nw = np.zeros((level.ni, level.nj), dtype=np.float32)
        self.coef = np.zeros((level.ni * level.nj, 9), dtype=np.float32)

    def set_stencil_from_f64(self, coef_f64: np.ndarray) -> None:
        c32 = np.ascontiguousarray(coef_f64, dtype=np.float32)
        self.coef = c32
        c2d = c32.reshape(self.ni, self.nj, 9)
        self.diag = np.ascontiguousarray(c2d[..., DIAGONAL_SLOT])
        inv_d = np.zeros((self.ni, self.nj), dtype=np.float32)
        inv_d[self.active_2d] = np.float32(1.0) / self.diag[self.active_2d]
        self.inv_diag = inv_d
        self.a_e = np.ascontiguousarray(c2d[..., 5])
        self.a_n = np.ascontiguousarray(c2d[..., 7])
        self.a_ne = np.ascontiguousarray(c2d[..., 8])
        self.a_nw = np.ascontiguousarray(c2d[..., 6])

    def set_transfers_from_f64(
        self,
        p_idx: np.ndarray | None,
        p_w: np.ndarray | None,
        r_idx: np.ndarray | None,
        r_w: np.ndarray | None,
    ) -> None:
        self.p_idx = p_idx
        self.p_w = None if p_w is None else np.ascontiguousarray(p_w, dtype=np.float32)
        self.r_idx = r_idx
        self.r_w = None if r_w is None else np.ascontiguousarray(r_w, dtype=np.float32)


def _apply_offdiag_5pt_f32(level: _CPULevelF32, x2d: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x2d, dtype=np.float32)
    out[:, :-1] += level.a_e[:, :-1] * x2d[:, 1:]
    out[:, 1:] += level.a_e[:, :-1] * x2d[:, :-1]
    out[:-1, :] += level.a_n[:-1, :] * x2d[1:, :]
    out[1:, :] += level.a_n[:-1, :] * x2d[:-1, :]
    return out


def _apply_offdiag_9pt_f32(level: _CPULevelF32, x2d: np.ndarray) -> np.ndarray:
    out = _apply_offdiag_5pt_f32(level, x2d)
    out[:-1, :-1] += level.a_ne[:-1, :-1] * x2d[1:, 1:]
    out[1:, 1:] += level.a_ne[:-1, :-1] * x2d[:-1, :-1]
    out[:-1, 1:] += level.a_nw[:-1, 1:] * x2d[1:, :-1]
    out[1:, :-1] += level.a_nw[:-1, 1:] * x2d[:-1, 1:]
    return out


def _apply_f32(level: _CPULevelF32, x2d: np.ndarray) -> np.ndarray:
    off = _apply_offdiag_5pt_f32(level, x2d) if level.is_5pt else _apply_offdiag_9pt_f32(level, x2d)
    out = level.diag * x2d + off
    out[~level.active_2d] = np.float32(0.0)
    return out


def _smooth_rbgs_f32(level: _CPULevelF32, x2d: np.ndarray, b2d: np.ndarray, omega: np.float32, reverse: bool) -> np.ndarray:
    x = x2d.copy()
    one_minus = np.float32(1.0) - omega
    if level.is_5pt:
        colors = (1, 0) if reverse else (0, 1)
        for c in colors:
            mask = level.rb_masks[c]
            if not mask.any():
                continue
            off = _apply_offdiag_5pt_f32(level, x)
            gs_val = (b2d[mask] - off[mask]) * level.inv_diag[mask]
            x[mask] = one_minus * x[mask] + omega * gs_val
    else:
        colors = (3, 2, 1, 0) if reverse else (0, 1, 2, 3)
        for c in colors:
            mask = level.c4_masks[c]
            if not mask.any():
                continue
            off = _apply_offdiag_9pt_f32(level, x)
            gs_val = (b2d[mask] - off[mask]) * level.inv_diag[mask]
            x[mask] = one_minus * x[mask] + omega * gs_val
    return x


def _smooth_jacobi_f32(level: _CPULevelF32, x2d: np.ndarray, b2d: np.ndarray, omega: np.float32) -> np.ndarray:
    ax = _apply_f32(level, x2d)
    return x2d + omega * level.inv_diag * (b2d - ax)


def _restrict_residual_f32(level: _CPULevelF32, x2d: np.ndarray, b2d: np.ndarray, nci: int, ncj: int) -> np.ndarray:
    assert level.r_idx is not None and level.r_w is not None
    res = (b2d - _apply_f32(level, x2d)).ravel()
    res_ext = np.append(res, np.float32(0.0))
    out = np.zeros(nci * ncj, dtype=np.float32)
    for k in range(9):
        out += level.r_w[:, k] * res_ext[level.r_idx[:, k]]
    return out.reshape(nci, ncj)


def _prolong_add_f32(level: _CPULevelF32, x2d: np.ndarray, xc2d: np.ndarray) -> np.ndarray:
    assert level.p_idx is not None and level.p_w is not None
    xc_ext = np.append(xc2d.ravel(), np.float32(0.0))
    corr = np.zeros(level.ni * level.nj, dtype=np.float32)
    for a in range(4):
        corr += level.p_w[:, a] * xc_ext[level.p_idx[:, a]]
    out = x2d + corr.reshape(level.ni, level.nj)
    out[~level.active_2d] = np.float32(0.0)
    return out


class MixedPrecisionECsimMG:
    """CPU reference FP32-smoothed / FP64-defect-corrected variable-coefficient MG solver.

    Provides ``update_operator(cond_r_eff, cond_z_eff)``, single-cycle FP32
    ``precondition(residual_f64)``, and full ``solve(rhs_f64, cond_r_eff,
    cond_z_eff, initial_phi=...)`` returning ``PoissonResult2D``.
    """

    def __init__(self, masks: MeshMasks, config: ECsimMGConfig = _DEFAULT_MG_CONFIG) -> None:
        self.masks = masks
        self.config = config
        self.unknown = masks.unknown_node
        self.base_hierarchy: MGHierarchy = build_hierarchy(
            masks, coarsest_max_unknowns=config.coarsest_max_unknowns
        )
        self.levels: list[_CPULevelF32] = [
            _CPULevelF32(level, is_5pt=(depth == 0))
            for depth, level in enumerate(self.base_hierarchy.levels)
        ]
        self.op_scale: float = 1.0
        self.coarsest_active_index: np.ndarray = self.base_hierarchy.coarsest_active_index
        self.coarsest_inverse_f32: np.ndarray = np.ascontiguousarray(
            self.base_hierarchy.coarsest_inverse, dtype=np.float32
        )
        self._cond_r_f64: np.ndarray = masks.cond_r.copy()
        self._cond_z_f64: np.ndarray = masks.cond_z.copy()
        self.update_operator(masks.cond_r, masks.cond_z)

    def update_operator(self, cond_r_eff: np.ndarray, cond_z_eff: np.ndarray) -> None:
        """Refresh level-0 conductances and all Galerkin coarse operators for new ``(cond_r, cond_z)``."""

        cond_r = np.asarray(cond_r_eff, dtype=np.float64)
        cond_z = np.asarray(cond_z_eff, dtype=np.float64)
        if cond_r.shape != self.masks.cond_r.shape or cond_z.shape != self.masks.cond_z.shape:
            raise PIC2DValidationError("effective conductance arrays have the wrong shape")
        if not np.isfinite(cond_r).all() or not np.isfinite(cond_z).all():
            raise PIC2DValidationError("effective conductances must be finite")
        if np.any(cond_r < 0.0) or np.any(cond_z < 0.0):
            raise PIC2DValidationError("effective conductances must be non-negative")

        self._cond_r_f64 = cond_r
        self._cond_z_f64 = cond_z
        coef_f64, _, op_scale = _level0_stencil_from_conductances(self.unknown, cond_r, cond_z)
        self.op_scale = op_scale

        base_levels = self.base_hierarchy.levels
        for depth, cpu_level in enumerate(self.levels):
            cpu_level.set_stencil_from_f64(coef_f64)
            if depth == len(self.levels) - 1:
                break
            nxt = base_levels[depth + 1]
            if self.config.update_transfers:
                _, _, active_c, p_idx, p_w = build_prolongation(
                    cpu_level.ni, cpu_level.nj, cpu_level.active, coef_f64
                )
                r_idx, r_w = build_restriction(p_idx, p_w, nxt.ni * nxt.nj)
                cpu_level.set_transfers_from_f64(p_idx, p_w, r_idx, r_w)
            else:
                base_lvl = base_levels[depth]
                assert base_lvl.p_idx is not None and base_lvl.p_w is not None
                p_idx, p_w, active_c = base_lvl.p_idx, base_lvl.p_w, nxt.active
            coef_f64 = galerkin_coarse_operator(
                cpu_level.ni, cpu_level.nj, coef_f64, p_idx, p_w, nxt.ni, nxt.nj, active_c
            )

        coarsest = self.levels[-1]
        active_idx, inv_f64 = _invert_coarsest(coarsest.active, coarsest.nbr, coef_f64)
        self.coarsest_active_index = active_idx
        self.coarsest_inverse_f32 = np.ascontiguousarray(inv_f64, dtype=np.float32)

    def _vcycle_f32(self, x2d: np.ndarray, b2d: np.ndarray, depth: int = 0) -> np.ndarray:
        level = self.levels[depth]
        if depth == len(self.levels) - 1:
            out = np.zeros(level.ni * level.nj, dtype=np.float32)
            idx = self.coarsest_active_index
            out[idx] = self.coarsest_inverse_f32 @ b2d.ravel()[idx]
            return out.reshape(level.ni, level.nj)

        if self.config.smoother == "rbgs":
            omega = np.float32(self.config.gs_omega)
            for _ in range(self.config.pre_sweeps):
                x2d = _smooth_rbgs_f32(level, x2d, b2d, omega, reverse=False)
        else:
            omega = np.float32(self.config.jacobi_omega)
            for _ in range(self.config.pre_sweeps):
                x2d = _smooth_jacobi_f32(level, x2d, b2d, omega)

        nxt = self.levels[depth + 1]
        b_c = _restrict_residual_f32(level, x2d, b2d, nxt.ni, nxt.nj)
        x_c = self._vcycle_f32(np.zeros((nxt.ni, nxt.nj), dtype=np.float32), b_c, depth + 1)
        x2d = _prolong_add_f32(level, x2d, x_c)

        if self.config.smoother == "rbgs":
            omega = np.float32(self.config.gs_omega)
            for _ in range(self.config.post_sweeps):
                x2d = _smooth_rbgs_f32(level, x2d, b2d, omega, reverse=True)
        else:
            omega = np.float32(self.config.jacobi_omega)
            for _ in range(self.config.post_sweeps):
                x2d = _smooth_jacobi_f32(level, x2d, b2d, omega)
        return x2d

    def precondition(self, residual_f64: np.ndarray) -> np.ndarray:
        """Apply one dynamically-scaled FP32 V-cycle to an FP64 residual array."""

        r_max = float(np.abs(residual_f64).max())
        if r_max == 0.0 or not isfinite(r_max):
            return np.zeros_like(residual_f64, dtype=np.float64)
        b_f32 = np.ascontiguousarray(residual_f64 * (1.0 / r_max), dtype=np.float32)
        b_f32[~self.unknown] = np.float32(0.0)
        x0_f32 = np.zeros_like(b_f32, dtype=np.float32)
        z_f32 = self._vcycle_f32(x0_f32, b_f32, 0)
        z_f64 = z_f32.astype(np.float64) * (r_max / self.op_scale)
        z_f64[~self.unknown] = 0.0
        return z_f64

    def _matvec_f64(self, x: np.ndarray) -> np.ndarray:
        out = apply_operator_conductances(self._cond_r_f64, self._cond_z_f64, x)
        out[~self.unknown] = 0.0
        return out

    def solve(
        self,
        rhs_f64: np.ndarray,
        cond_r_eff: np.ndarray,
        cond_z_eff: np.ndarray,
        initial_phi: np.ndarray | None = None,
        *,
        potentials: BoundaryPotentials | None = None,
    ) -> PoissonResult2D:
        """Solve the FP64 variable-coefficient system with FP32 MG preconditioning.

        If ``potentials`` is provided, ``rhs_f64`` is interpreted as the nodal
        charge array ``Q`` and Dirichlet boundary fluxes are subtracted before
        solving; otherwise ``rhs_f64`` is the unknown-block RHS directly.
        """

        rhs_in = np.asarray(rhs_f64, dtype=np.float64)
        if rhs_in.shape != self.masks.grid.node_shape or not np.isfinite(rhs_in).all():
            raise PIC2DValidationError("rhs_f64 has the wrong shape or is nonfinite")
        self.update_operator(cond_r_eff, cond_z_eff)

        if potentials is not None:
            boundary = boundary_potential_array(self.masks, potentials)
            rhs = rhs_in - apply_operator_conductances(self._cond_r_f64, self._cond_z_f64, boundary)
            rhs[~self.unknown] = 0.0
        else:
            boundary = np.zeros(self.masks.grid.node_shape, dtype=np.float64)
            rhs = np.where(self.unknown, rhs_in, 0.0)

        rhs_norm = float(np.linalg.norm(rhs))
        tolerance = max(self.config.absolute_tolerance, self.config.relative_tolerance * rhs_norm)
        x = np.zeros_like(rhs)
        if initial_phi is not None:
            init = np.asarray(initial_phi, dtype=np.float64)
            if init.shape != rhs.shape or not np.isfinite(init).all():
                raise PIC2DValidationError("initial_phi has the wrong shape or is nonfinite")
            x[self.unknown] = init[self.unknown]

        residual = rhs - self._matvec_f64(x)
        initial_norm = float(np.linalg.norm(residual))
        true_residual = initial_norm
        final_norm = initial_norm
        iterations = 0

        if self.config.solver_mode == "defect_correction":
            while true_residual > tolerance and iterations < self.config.max_iterations:
                iterations += 1
                z = self.precondition(residual)
                x += z
                residual = rhs - self._matvec_f64(x)
                true_residual = float(np.linalg.norm(residual))
                final_norm = true_residual
        else:
            # Truncated Flexible PCG (Notay 2000) in FP64 with FP32 V-cycle preconditioner
            restarts = 0
            window = self.config.fcg_window
            while true_residual > tolerance and iterations < self.config.max_iterations and restarts <= 3:
                p_hist: list[np.ndarray] = []
                q_hist: list[np.ndarray] = []
                d_hist: list[float] = []
                while iterations < self.config.max_iterations:
                    iterations += 1
                    z = self.precondition(residual)
                    p = z.copy()
                    for p_prev, q_prev, d_prev in zip(p_hist, q_hist, d_hist):
                        beta = -float(np.vdot(z, q_prev)) / d_prev
                        p += beta * p_prev
                    q = self._matvec_f64(p)
                    denom = float(np.vdot(p, q))
                    if not isfinite(denom) or denom <= 0.0:
                        # Fallback to steepest preconditioned descent if FP32 noise breaks direction
                        p = z
                        q = self._matvec_f64(p)
                        denom = float(np.vdot(p, q))
                        if not isfinite(denom) or denom <= 0.0:
                            raise PIC2DConvergenceError("mixed-precision FCG lost positive definiteness")
                        p_hist.clear()
                        q_hist.clear()
                        d_hist.clear()
                    alpha = float(np.vdot(p, residual)) / denom
                    x += alpha * p
                    residual -= alpha * q
                    final_norm = float(np.linalg.norm(residual))
                    if not isfinite(final_norm):
                        raise PIC2DConvergenceError("mixed-precision FCG residual became nonfinite")
                    if final_norm <= tolerance:
                        break
                    p_hist.append(p)
                    q_hist.append(q)
                    d_hist.append(denom)
                    if len(p_hist) > window:
                        p_hist.pop(0)
                        q_hist.pop(0)
                        d_hist.pop(0)
                residual = rhs - self._matvec_f64(x)
                true_residual = float(np.linalg.norm(residual))
                restarts += 1

        converged = isfinite(true_residual) and true_residual <= tolerance
        diagnostics = PoissonDiagnostics2D(
            bool(converged), iterations, initial_norm, final_norm, true_residual, tolerance, rhs_norm
        )
        if not converged:
            raise PIC2DConvergenceError(
                f"MixedPrecisionECsimMG did not meet its residual contract: {diagnostics.to_dict()}"
            )
        phi = boundary.copy()
        phi[self.unknown] = x[self.unknown]
        if not np.isfinite(phi).all():
            raise PIC2DConvergenceError("MixedPrecisionECsimMG potential is nonfinite")
        return PoissonResult2D(phi, diagnostics)

    def solve_modified(
        self,
        node_charge_c: np.ndarray,
        potentials: BoundaryPotentials,
        chi_node: np.ndarray,
        *,
        initial_phi_v: np.ndarray | None = None,
    ) -> PoissonResult2D:
        """Drop-in counterpart to ``Poisson2D.solve_modified`` using FP32-MG / FP64-FCG."""

        cond_r_eff, cond_z_eff, _ = modified_conductances(self.masks, chi_node)
        return self.solve(
            node_charge_c, cond_r_eff, cond_z_eff, initial_phi=initial_phi_v, potentials=potentials
        )


# --------------------------------------------------------------------------- Warp GPU/CPU kernels

if wp is not None:
    F32 = wp.float32
    F64 = wp.float64

    @wp.func
    def _ecsim_mg_apply_f32(
        n: int,
        i: int,
        j: int,
        ni: int,
        nj: int,
        x: wp.array(dtype=F32),
        diag: wp.array(dtype=F32),
        a_e: wp.array(dtype=F32),
        a_n: wp.array(dtype=F32),
        a_ne: wp.array(dtype=F32),
        a_nw: wp.array(dtype=F32),
    ) -> F32:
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

    @wp.kernel
    def ecsim_mg_update_level0_f32_kernel(
        cond_r: wp.array(dtype=F64),
        cond_z: wp.array(dtype=F64),
        unknown: wp.array(dtype=wp.int32),
        nr: int,
        nz: int,
        inv_scale: F64,
        diag: wp.array(dtype=F32),
        inv_diag: wp.array(dtype=F32),
        a_e: wp.array(dtype=F32),
        a_n: wp.array(dtype=F32),
    ):
        """Assemble normalized FP32 5-point level-0 stencil from FP64 edge conductances."""

        n = wp.tid()
        nj = nz + 1
        i = n / nj
        j = n - i * nj
        if unknown[n] == 0:
            diag[n] = F32(0.0)
            inv_diag[n] = F32(0.0)
            a_e[n] = F32(0.0)
            a_n[n] = F32(0.0)
            return
        d = F64(0.0)
        ae = F64(0.0)
        an = F64(0.0)
        if i < nr:
            cr = cond_r[i * nj + j]
            d += cr
            if unknown[n + nj] != 0:
                an = -cr
        if i > 0:
            d += cond_r[(i - 1) * nj + j]
        if j < nz:
            cz = cond_z[i * nz + j]
            d += cz
            if unknown[n + 1] != 0:
                ae = -cz
        if j > 0:
            d += cond_z[i * nz + (j - 1)]
        d_s = F32(d * inv_scale)
        diag[n] = d_s
        inv_diag[n] = F32(1.0) / d_s
        a_e[n] = F32(ae * inv_scale)
        a_n[n] = F32(an * inv_scale)

    @wp.kernel
    def ecsim_mg_galerkin_f32_kernel(
        ni_f: int,
        nj_f: int,
        f_active: wp.array(dtype=wp.int32),
        f_diag: wp.array(dtype=F32),
        f_ae: wp.array(dtype=F32),
        f_an: wp.array(dtype=F32),
        f_ane: wp.array(dtype=F32),
        f_anw: wp.array(dtype=F32),
        r_idx: wp.array(dtype=wp.int32),
        r_w: wp.array(dtype=F32),
        p_idx: wp.array(dtype=wp.int32),
        p_w: wp.array(dtype=F32),
        c_active: wp.array(dtype=wp.int32),
        nj_c: int,
        c_diag: wp.array(dtype=F32),
        c_inv_diag: wp.array(dtype=F32),
        c_ae: wp.array(dtype=F32),
        c_an: wp.array(dtype=F32),
        c_ane: wp.array(dtype=F32),
        c_anw: wp.array(dtype=F32),
    ):
        """Compute coarse Galerkin 9-point stencil ``A_c = P^T A_f P`` directly in FP32 on device."""

        c = wp.tid()
        if c_active[c] == 0:
            c_diag[c] = F32(0.0)
            c_inv_diag[c] = F32(0.0)
            c_ae[c] = F32(0.0)
            c_an[c] = F32(0.0)
            c_ane[c] = F32(0.0)
            c_anw[c] = F32(0.0)
            return

        ci = c / nj_c
        cj = c - ci * nj_c
        acc_d = F32(0.0)
        acc_e = F32(0.0)
        acc_n = F32(0.0)
        acc_ne = F32(0.0)
        acc_nw = F32(0.0)

        base_r = c * 9
        for kc in range(9):
            f = r_idx[base_r + kc]
            if f < 0 or f_active[f] == 0:
                continue
            wf = r_w[base_r + kc]
            fi = f / nj_f
            fj = f - fi * nj_f
            # Loop over the 9 stencil neighbours g of fine node f
            for di in range(-1, 2):
                gi = fi + di
                if gi < 0 or gi >= ni_f:
                    continue
                for dj in range(-1, 2):
                    gj = fj + dj
                    if gj < 0 or gj >= nj_f:
                        continue
                    g = gi * nj_f + gj
                    afg = F32(0.0)
                    if di == 0 and dj == 0:
                        afg = f_diag[f]
                    elif di == 0 and dj == 1:
                        afg = f_ae[f]
                    elif di == 0 and dj == -1:
                        afg = f_ae[f - 1]
                    elif di == 1 and dj == 0:
                        afg = f_an[f]
                    elif di == -1 and dj == 0:
                        afg = f_an[f - nj_f]
                    elif di == 1 and dj == 1:
                        afg = f_ane[f]
                    elif di == -1 and dj == -1:
                        afg = f_ane[f - nj_f - 1]
                    elif di == 1 and dj == -1:
                        afg = f_anw[f]
                    elif di == -1 and dj == 1:
                        afg = f_anw[f - nj_f + 1]
                    if afg == F32(0.0):
                        continue
                    w_fg = wf * afg
                    base_p = g * 4
                    for pb in range(4):
                        cb = p_idx[base_p + pb]
                        if cb < 0 or c_active[cb] == 0:
                            continue
                        val = w_fg * p_w[base_p + pb]
                        cbi = cb / nj_c
                        cbj = cb - cbi * nj_c
                        ddi = cbi - ci
                        ddj = cbj - cj
                        if ddi == 0 and ddj == 0:
                            acc_d += val
                        elif ddi == 0 and ddj == 1:
                            acc_e += val
                        elif ddi == 1 and ddj == 0:
                            acc_n += val
                        elif ddi == 1 and ddj == 1:
                            acc_ne += val
                        elif ddi == 1 and ddj == -1:
                            acc_nw += val

        c_diag[c] = acc_d
        c_inv_diag[c] = F32(1.0) / acc_d if acc_d > F32(0.0) else F32(0.0)
        c_ae[c] = acc_e
        c_an[c] = acc_n
        c_ane[c] = acc_ne
        c_anw[c] = acc_nw

    @wp.kernel
    def ecsim_mg_rbgs_5pt_f32_kernel(
        x: wp.array(dtype=F32),
        b: wp.array(dtype=F32),
        active: wp.array(dtype=wp.int32),
        ni: int,
        nj: int,
        inv_diag: wp.array(dtype=F32),
        a_e: wp.array(dtype=F32),
        a_n: wp.array(dtype=F32),
        omega: F32,
        color: int,
    ):
        """Race-free 2-color Red-Black Gauss-Seidel sweep in FP32 on the 5-point finest level."""

        n = wp.tid()
        if active[n] == 0:
            x[n] = F32(0.0)
            return
        i = n / nj
        j = n - i * nj
        if ((i + j) & 1) != color:
            return
        off = F32(0.0)
        if j + 1 < nj:
            off += a_e[n] * x[n + 1]
        if j > 0:
            off += a_e[n - 1] * x[n - 1]
        if i + 1 < ni:
            off += a_n[n] * x[n + nj]
        if i > 0:
            off += a_n[n - nj] * x[n - nj]
        gs = (b[n] - off) * inv_diag[n]
        x[n] = (F32(1.0) - omega) * x[n] + omega * gs

    @wp.kernel
    def ecsim_mg_gs4_9pt_f32_kernel(
        x: wp.array(dtype=F32),
        b: wp.array(dtype=F32),
        active: wp.array(dtype=wp.int32),
        ni: int,
        nj: int,
        inv_diag: wp.array(dtype=F32),
        a_e: wp.array(dtype=F32),
        a_n: wp.array(dtype=F32),
        a_ne: wp.array(dtype=F32),
        a_nw: wp.array(dtype=F32),
        omega: F32,
        color: int,
    ):
        """Race-free 4-color Gauss-Seidel sweep in FP32 on 9-point Galerkin coarse levels."""

        n = wp.tid()
        if active[n] == 0:
            x[n] = F32(0.0)
            return
        i = n / nj
        j = n - i * nj
        if (((i & 1) * 2) + (j & 1)) != color:
            return
        off = F32(0.0)
        if j + 1 < nj:
            off += a_e[n] * x[n + 1]
        if j > 0:
            off += a_e[n - 1] * x[n - 1]
        if i + 1 < ni:
            off += a_n[n] * x[n + nj]
            if j + 1 < nj:
                off += a_ne[n] * x[n + nj + 1]
            if j > 0:
                off += a_nw[n] * x[n + nj - 1]
        if i > 0:
            off += a_n[n - nj] * x[n - nj]
            if j > 0:
                off += a_ne[n - nj - 1] * x[n - nj - 1]
            if j + 1 < nj:
                off += a_nw[n - nj + 1] * x[n - nj + 1]
        gs = (b[n] - off) * inv_diag[n]
        x[n] = (F32(1.0) - omega) * x[n] + omega * gs

    @wp.kernel
    def ecsim_mg_jacobi_f32_kernel(
        x_in: wp.array(dtype=F32),
        b: wp.array(dtype=F32),
        active: wp.array(dtype=wp.int32),
        ni: int,
        nj: int,
        diag: wp.array(dtype=F32),
        inv_diag: wp.array(dtype=F32),
        a_e: wp.array(dtype=F32),
        a_n: wp.array(dtype=F32),
        a_ne: wp.array(dtype=F32),
        a_nw: wp.array(dtype=F32),
        omega: F32,
        x_out: wp.array(dtype=F32),
    ):
        n = wp.tid()
        if active[n] == 0:
            x_out[n] = F32(0.0)
            return
        i = n / nj
        j = n - i * nj
        ax = _ecsim_mg_apply_f32(n, i, j, ni, nj, x_in, diag, a_e, a_n, a_ne, a_nw)
        x_out[n] = x_in[n] + omega * inv_diag[n] * (b[n] - ax)

    @wp.kernel
    def ecsim_mg_restrict_f32_kernel(
        x: wp.array(dtype=F32),
        b: wp.array(dtype=F32),
        active: wp.array(dtype=wp.int32),
        ni: int,
        nj: int,
        diag: wp.array(dtype=F32),
        a_e: wp.array(dtype=F32),
        a_n: wp.array(dtype=F32),
        a_ne: wp.array(dtype=F32),
        a_nw: wp.array(dtype=F32),
        r_idx: wp.array(dtype=wp.int32),
        r_w: wp.array(dtype=F32),
        b_coarse: wp.array(dtype=F32),
        x_coarse: wp.array(dtype=F32),
    ):
        c = wp.tid()
        acc = F32(0.0)
        base = c * 9
        for k in range(9):
            f = r_idx[base + k]
            if f >= 0 and active[f] != 0:
                i = f / nj
                j = f - i * nj
                acc += r_w[base + k] * (b[f] - _ecsim_mg_apply_f32(f, i, j, ni, nj, x, diag, a_e, a_n, a_ne, a_nw))
        b_coarse[c] = acc
        x_coarse[c] = F32(0.0)

    @wp.kernel
    def ecsim_mg_prolong_f32_kernel(
        x_coarse: wp.array(dtype=F32),
        p_idx: wp.array(dtype=wp.int32),
        p_w: wp.array(dtype=F32),
        active: wp.array(dtype=wp.int32),
        x: wp.array(dtype=F32),
    ):
        n = wp.tid()
        if active[n] == 0:
            x[n] = F32(0.0)
            return
        acc = F32(0.0)
        base = n * 4
        for a in range(4):
            c = p_idx[base + a]
            if c >= 0:
                acc += p_w[base + a] * x_coarse[c]
        x[n] = x[n] + acc

    @wp.kernel
    def ecsim_mg_dense_f32_kernel(
        g_t: wp.array(dtype=F32),
        gather: wp.array(dtype=wp.int32),
        na: int,
        b: wp.array(dtype=F32),
        x: wp.array(dtype=F32),
    ):
        a = wp.tid()
        acc = F32(0.0)
        for k in range(na):
            acc += g_t[k * na + a] * b[gather[k]]
        x[gather[a]] = acc

    @wp.kernel
    def ecsim_mg_scale_f64_to_f32_kernel(
        r_f64: wp.array(dtype=F64),
        unknown: wp.array(dtype=wp.int32),
        inv_r_scale: F64,
        b_f32: wp.array(dtype=F32),
        x_f32: wp.array(dtype=F32),
    ):
        n = wp.tid()
        if unknown[n] == 0:
            b_f32[n] = F32(0.0)
        else:
            b_f32[n] = F32(r_f64[n] * inv_r_scale)
        x_f32[n] = F32(0.0)

    @wp.kernel
    def ecsim_mg_unscale_f32_to_f64_kernel(
        x_f32: wp.array(dtype=F32),
        unknown: wp.array(dtype=wp.int32),
        factor: F64,
        z_f64: wp.array(dtype=F64),
    ):
        n = wp.tid()
        if unknown[n] == 0:
            z_f64[n] = F64(0.0)
        else:
            z_f64[n] = F64(x_f32[n]) * factor

    @wp.kernel
    def ecsim_mg_axpy_f64_kernel(
        y: wp.array(dtype=F64),
        alpha: F64,
        x: wp.array(dtype=F64),
    ):
        n = wp.tid()
        y[n] = y[n] + alpha * x[n]

    @wp.kernel
    def ecsim_mg_sub_f64_kernel(
        a: wp.array(dtype=F64),
        b: wp.array(dtype=F64),
        unknown: wp.array(dtype=wp.int32),
        out: wp.array(dtype=F64),
    ):
        n = wp.tid()
        if unknown[n] == 0:
            out[n] = F64(0.0)
        else:
            out[n] = a[n] - b[n]

    @wp.kernel
    def ecsim_mg_coarsest_sgs_f32_kernel(
        x: wp.array(dtype=F32),
        b: wp.array(dtype=F32),
        active: wp.array(dtype=wp.int32),
        ni: int,
        nj: int,
        inv_diag: wp.array(dtype=F32),
        a_e: wp.array(dtype=F32),
        a_n: wp.array(dtype=F32),
        a_ne: wp.array(dtype=F32),
        a_nw: wp.array(dtype=F32),
        half_sweeps: int,
    ):
        """Fused single-launch symmetric Gauss-Seidel solver on the tiny coarsest level."""

        count = ni * nj
        for n in range(count):
            x[n] = F32(0.0)
        for _ in range(half_sweeps):
            # Forward sweep
            for n in range(count):
                if active[n] != 0:
                    i = n / nj
                    j = n - i * nj
                    off = F32(0.0)
                    if j + 1 < nj:
                        off += a_e[n] * x[n + 1]
                    if j > 0:
                        off += a_e[n - 1] * x[n - 1]
                    if i + 1 < ni:
                        off += a_n[n] * x[n + nj]
                        if j + 1 < nj:
                            off += a_ne[n] * x[n + nj + 1]
                        if j > 0:
                            off += a_nw[n] * x[n + nj - 1]
                    if i > 0:
                        off += a_n[n - nj] * x[n - nj]
                        if j > 0:
                            off += a_ne[n - nj - 1] * x[n - nj - 1]
                        if j + 1 < nj:
                            off += a_nw[n - nj + 1] * x[n - nj + 1]
                    x[n] = (b[n] - off) * inv_diag[n]
            # Backward sweep (ensures exact symmetry M = (D + L) D^-1 (D + U) for PCG)
            for k in range(count):
                n = count - 1 - k
                if active[n] != 0:
                    i = n / nj
                    j = n - i * nj
                    off = F32(0.0)
                    if j + 1 < nj:
                        off += a_e[n] * x[n + 1]
                    if j > 0:
                        off += a_e[n - 1] * x[n - 1]
                    if i + 1 < ni:
                        off += a_n[n] * x[n + nj]
                        if j + 1 < nj:
                            off += a_ne[n] * x[n + nj + 1]
                        if j > 0:
                            off += a_nw[n] * x[n + nj - 1]
                    if i > 0:
                        off += a_n[n - nj] * x[n - nj]
                        if j > 0:
                            off += a_ne[n - nj - 1] * x[n - nj - 1]
                        if j + 1 < nj:
                            off += a_nw[n - nj + 1] * x[n - nj + 1]
                    x[n] = (b[n] - off) * inv_diag[n]

    @wp.kernel
    def ecsim_mg_zero_slot_kernel(buf: wp.array(dtype=F64), slot: int):
        buf[slot] = F64(0.0)

    @wp.kernel
    def ecsim_mg_max_diag_kernel(
        cond_r: wp.array(dtype=F64),
        cond_z: wp.array(dtype=F64),
        unknown: wp.array(dtype=wp.int32),
        nr: int,
        nz: int,
        scalars: wp.array(dtype=F64),
        slot: int,
    ):
        n = wp.tid()
        if unknown[n] == 0:
            return
        stride = nz + 1
        i = n / stride
        j = n - i * stride
        d = F64(0.0)
        if i < nr:
            d += cond_r[i * stride + j]
        if i > 0:
            d += cond_r[(i - 1) * stride + j]
        if j < nz:
            d += cond_z[i * nz + j]
        if j > 0:
            d += cond_z[i * nz + (j - 1)]
        wp.atomic_max(scalars, slot, d)

    @wp.kernel
    def ecsim_mg_update_level0_f32_dev_kernel(
        cond_r: wp.array(dtype=F64),
        cond_z: wp.array(dtype=F64),
        unknown: wp.array(dtype=wp.int32),
        nr: int,
        nz: int,
        scalars: wp.array(dtype=F64),
        scale_slot: int,
        diag: wp.array(dtype=F32),
        inv_diag: wp.array(dtype=F32),
        a_e: wp.array(dtype=F32),
        a_n: wp.array(dtype=F32),
    ):
        n = wp.tid()
        stride = nz + 1
        i = n / stride
        j = n - i * stride
        s_val = scalars[scale_slot]
        inv_scale = F64(1.0) / s_val if s_val > F64(0.0) else F64(1.0)
        if unknown[n] == 0:
            diag[n] = F32(0.0)
            inv_diag[n] = F32(0.0)
            a_e[n] = F32(0.0)
            a_n[n] = F32(0.0)
            return
        d = F64(0.0)
        ce = F64(0.0)
        cn = F64(0.0)
        if i < nr:
            c = cond_r[i * stride + j]
            d += c
            if unknown[n + stride] != 0:
                cn = -c
        if i > 0:
            d += cond_r[(i - 1) * stride + j]
        if j < nz:
            c = cond_z[i * nz + j]
            d += c
            if unknown[n + 1] != 0:
                ce = -c
        if j > 0:
            d += cond_z[i * nz + (j - 1)]
        ds = F32(d * inv_scale)
        diag[n] = ds
        inv_diag[n] = F32(1.0) / ds if ds > F32(0.0) else F32(0.0)
        a_e[n] = F32(ce * inv_scale)
        a_n[n] = F32(cn * inv_scale)

    @wp.kernel
    def ecsim_mg_coarsest_zero_kernel(x: wp.array(dtype=F32)):
        x[wp.tid()] = F32(0.0)

    @wp.kernel
    def ecsim_mg_scale_f64_to_f32_dev_kernel(
        r_f64: wp.array(dtype=F64),
        unknown: wp.array(dtype=wp.int32),
        scalars: wp.array(dtype=F64),
        rr_slot: int,
        b_f32: wp.array(dtype=F32),
        x_f32: wp.array(dtype=F32),
    ):
        n = wp.tid()
        rr = scalars[rr_slot]
        if unknown[n] == 0 or rr <= F64(0.0):
            b_f32[n] = F32(0.0)
        else:
            b_f32[n] = F32(r_f64[n] / wp.sqrt(rr))
        x_f32[n] = F32(0.0)

    @wp.kernel
    def ecsim_mg_unscale_f32_to_f64_dev_kernel(
        x_f32: wp.array(dtype=F32),
        unknown: wp.array(dtype=wp.int32),
        scalars: wp.array(dtype=F64),
        rr_slot: int,
        scale_slot: int,
        z_f64: wp.array(dtype=F64),
    ):
        n = wp.tid()
        rr = scalars[rr_slot]
        op_s = scalars[scale_slot]
        if unknown[n] == 0 or rr <= F64(0.0) or op_s <= F64(0.0):
            z_f64[n] = F64(0.0)
        else:
            z_f64[n] = F64(x_f32[n]) * (wp.sqrt(rr) / op_s)

    @wp.kernel
    def ecsim_mg_pcg_alpha_kernel(scalars: wp.array(dtype=F64)):
        rz = scalars[0]
        pq = scalars[1]
        scalars[2] = rz / pq if (pq > F64(0.0) and rz > F64(0.0)) else F64(0.0)
        scalars[1] = F64(0.0)

    @wp.kernel
    def ecsim_mg_pcg_xr_update_kernel(
        x: wp.array(dtype=F64),
        r: wp.array(dtype=F64),
        p: wp.array(dtype=F64),
        q: wp.array(dtype=F64),
        unknown: wp.array(dtype=wp.int32),
        scalars: wp.array(dtype=F64),
    ):
        n = wp.tid()
        if unknown[n] == 0:
            r[n] = F64(0.0)
            return
        a = scalars[2]
        x[n] = x[n] + a * p[n]
        r[n] = r[n] - a * q[n]

    @wp.kernel
    def ecsim_mg_pcg_beta_kernel(scalars: wp.array(dtype=F64)):
        rz_old = scalars[0]
        rz_new = scalars[4]
        scalars[3] = rz_new / rz_old if (rz_old > F64(0.0) and rz_new > F64(0.0)) else F64(0.0)
        scalars[0] = rz_new

    @wp.kernel
    def ecsim_mg_pcg_dir_kernel(
        p: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        unknown: wp.array(dtype=wp.int32),
        scalars: wp.array(dtype=F64),
    ):
        n = wp.tid()
        if unknown[n] == 0:
            p[n] = F64(0.0)
        else:
            p[n] = z[n] + scalars[3] * p[n]

    @wp.kernel
    def ecsim_mg_rhs_with_boundary_kernel(
        source: wp.array(dtype=F64),
        a_boundary: wp.array(dtype=F64),
        unknown: wp.array(dtype=wp.int32),
        rhs: wp.array(dtype=F64),
    ):
        n = wp.tid()
        if unknown[n] == 0:
            rhs[n] = F64(0.0)
        else:
            rhs[n] = source[n] - a_boundary[n]

    @wp.kernel
    def ecsim_mg_matvec_all_kernel(
        phi: wp.array(dtype=F64),
        cond_r: wp.array(dtype=F64),
        cond_z: wp.array(dtype=F64),
        nr: int,
        nz: int,
        out: wp.array(dtype=F64),
    ):
        """Apply symmetric conductance Laplacian A * phi on all nodes (including Dirichlet boundary contribution)."""

        n = wp.tid()
        stride = nz + 1
        i = n / stride
        j = n - i * stride
        v = phi[n]
        acc = F64(0.0)
        if i < nr:
            acc += cond_r[i * stride + j] * (v - phi[n + stride])
        if i > 0:
            acc += cond_r[(i - 1) * stride + j] * (v - phi[n - stride])
        if j < nz:
            acc += cond_z[i * nz + j] * (v - phi[n + 1])
        if j > 0:
            acc += cond_z[i * nz + (j - 1)] * (v - phi[n - 1])
        out[n] = acc


class _WarpLevelF32:
    """Device FP32 arrays for one level of ``WarpECsimMG``."""

    __slots__ = (
        "a_e",
        "a_n",
        "a_ne",
        "a_nw",
        "active",
        "b",
        "count",
        "diag",
        "inv_diag",
        "ni",
        "nj",
        "p_idx",
        "p_w",
        "r_idx",
        "r_w",
        "t",
        "x",
    )

    def __init__(self, level: MGLevel, device: Any) -> None:
        i32 = lambda a: wp.array(np.ascontiguousarray(a, dtype=np.int32).ravel(), dtype=wp.int32, device=device)
        f32 = lambda a: wp.array(np.ascontiguousarray(a, dtype=np.float32).ravel(), dtype=wp.float32, device=device)
        zeros = lambda: wp.zeros(level.node_count, dtype=wp.float32, device=device)
        self.ni, self.nj = level.ni, level.nj
        self.count = level.node_count
        self.active = i32(level.active)
        self.diag = zeros()
        self.inv_diag = zeros()
        self.a_e = zeros()
        self.a_n = zeros()
        self.a_ne = zeros()
        self.a_nw = zeros()
        self.x = zeros()
        self.t = zeros()
        self.b = zeros()
        if level.p_idx is not None and level.p_w is not None and level.r_idx is not None and level.r_w is not None:
            self.p_idx = i32(level.p_idx)
            self.p_w = f32(level.p_w)
            self.r_idx = i32(level.r_idx)
            self.r_w = f32(level.r_w)
        else:
            self.p_idx = self.p_w = self.r_idx = self.r_w = None


class WarpECsimMG:
    """CUDA / Warp FP32-smoothed, FP64-defect-corrected variable-coefficient MG solver.

    Mirrors ``MixedPrecisionECsimMG`` with identical ``solve(rhs_f64, cond_r_eff,
    cond_z_eff, initial_phi=...)`` API.  FP32 V-cycles execute entirely on the
    Warp device while outer residual evaluations and Flexible-PCG updates run in
    FP64 to guarantee ``1e-10`` true residual accuracy.
    """

    def __init__(
        self,
        masks: MeshMasks,
        device: Any,
        config: ECsimMGConfig = _DEFAULT_MG_CONFIG,
        *,
        use_graph: bool = True,
        device_coarsest: bool = False,
        coarsest_gs_sweeps: int = 24,
        block_iterations: int = 4,
        fuse_l0: bool = True,
    ) -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is unavailable")
        self.masks = masks
        self.device = device
        self.config = config
        self.use_graph = bool(use_graph) and getattr(device, "is_cuda", False)
        self.device_coarsest = bool(device_coarsest)
        self.coarsest_gs_sweeps = int(max(4, coarsest_gs_sweeps))
        self.block_iterations = int(max(1, block_iterations))
        self.fuse_l0 = bool(fuse_l0)
        self.nr, self.nz = masks.grid.cell_shape
        self.node_count = int(np.prod(masks.grid.node_shape))
        self.unknown_mask = masks.unknown_node
        coarsest_limit = min(config.coarsest_max_unknowns, 64) if self.device_coarsest else config.coarsest_max_unknowns
        self.hierarchy: MGHierarchy = build_hierarchy(
            masks, coarsest_max_unknowns=coarsest_limit
        )
        self.levels: list[_WarpLevelF32] = [_WarpLevelF32(lvl, device) for lvl in self.hierarchy.levels]

        self.unknown = wp.array(
            np.ascontiguousarray(masks.unknown_node, dtype=np.int32).ravel(), dtype=wp.int32, device=device
        )
        self.d_cond_r = wp.zeros(masks.cond_r.size, dtype=wp.float64, device=device)
        self.d_cond_z = wp.zeros(masks.cond_z.size, dtype=wp.float64, device=device)
        self.d_rhs = wp.zeros(self.node_count, dtype=wp.float64, device=device)
        self.d_x = wp.zeros(self.node_count, dtype=wp.float64, device=device)
        self.d_r = wp.zeros(self.node_count, dtype=wp.float64, device=device)
        self.d_z = wp.zeros(self.node_count, dtype=wp.float64, device=device)
        self.d_p = wp.zeros(self.node_count, dtype=wp.float64, device=device)
        self.d_q = wp.zeros(self.node_count, dtype=wp.float64, device=device)
        self.d_ax = wp.zeros(self.node_count, dtype=wp.float64, device=device)
        self.d_boundary = wp.zeros(self.node_count, dtype=wp.float64, device=device)
        self.d_phi = wp.zeros(self.node_count, dtype=wp.float64, device=device)

        self.coarsest_active_index = self.hierarchy.coarsest_active_index
        self.coarsest_count = int(self.coarsest_active_index.size)
        self.coarsest_gather = wp.array(
            np.ascontiguousarray(self.coarsest_active_index, dtype=np.int32), dtype=wp.int32, device=device
        )
        self.coarsest_inv_t = wp.zeros(self.coarsest_count * self.coarsest_count, dtype=wp.float32, device=device)
        self._coarsest_nbr = neighbour_table(self.levels[-1].ni, self.levels[-1].nj)

        # Reduction scratch for FP64 dot products & device-side PCG scalars:
        # [0]=rz_old, [1]=pq, [2]=alpha, [3]=beta, [4]=rz_new, [5]=rr, [6]=rhs_sq, [7]=op_scale
        self.threads = int(min(REDUCTION_THREADS, max(64, self.node_count)))
        self.groups = (self.threads + REDUCTION_GROUP - 1) // REDUCTION_GROUP
        self.partial = wp.zeros(self.threads, dtype=wp.float64, device=device)
        self.stage = wp.zeros(self.groups, dtype=wp.float64, device=device)
        self.scalar = wp.zeros(1, dtype=wp.float64, device=device)
        self.d_scalars = wp.zeros(8, dtype=wp.float64, device=device)

        # FCG Krylov basis storage on device (window + 1 slots so the current slot never aliases history)
        self._ring = config.fcg_window + 1
        self._p_bufs = [wp.zeros(self.node_count, dtype=wp.float64, device=device) for _ in range(self._ring)]
        self._q_bufs = [wp.zeros(self.node_count, dtype=wp.float64, device=device) for _ in range(self._ring)]

        self._update_graph: Any = None
        self._vcycle_graph: Any = None
        self._init_pcg_graph: Any = None
        self._pcg_block_graph: Any = None
        self._cuda_mg: Any = None
        self._vcycle_plan: Any = None
        if self.device.is_cuda:
            from .cuda_ecsim_mg import get_cuda_ecsim_mg_kernels

            self._cuda_mg = get_cuda_ecsim_mg_kernels(self.device)
            if self._cuda_mg is not None and self.device_coarsest and self.config.smoother == "rbgs":
                self._vcycle_plan = self._cuda_mg.build_vcycle_plan(self.levels)
        self.op_scale: float = 1.0
        if self.device_coarsest:
            wp.copy(
                self.d_cond_r,
                wp.array(np.ascontiguousarray(masks.cond_r, dtype=np.float64).ravel(), dtype=wp.float64, device=device),
            )
            wp.copy(
                self.d_cond_z,
                wp.array(np.ascontiguousarray(masks.cond_z, dtype=np.float64).ravel(), dtype=wp.float64, device=device),
            )
            self.update_operator_device(self.d_cond_r, self.d_cond_z)
        else:
            self.update_operator(masks.cond_r, masks.cond_z)

    def _dot_to_slot(self, a: Any, b: Any, slot: int) -> None:
        if self._cuda_mg is not None:
            self._cuda_mg.dot_f64(a, b, self.node_count, self.d_scalars, slot)
            return
        wp.launch(
            dot_stride_kernel,
            dim=self.threads,
            inputs=[a, b, self.node_count, self.threads, self.partial],
            device=self.device,
        )
        wp.launch(
            reduce_stage_kernel,
            dim=self.groups,
            inputs=[self.partial, self.threads, REDUCTION_GROUP, self.stage],
            device=self.device,
        )
        wp.launch(
            final_sum_kernel,
            dim=1,
            inputs=[self.stage, self.groups, self.d_scalars, slot],
            device=self.device,
        )

    def _matvec_and_dot_to_slot(self, p_dev: Any, q_dev: Any, slot: int) -> None:
        if self._cuda_mg is not None:
            self._cuda_mg.matvec_dot_f64(
                p_dev, self.unknown, self.d_cond_r, self.d_cond_z, self.nr, self.nz, q_dev, self.d_scalars, slot
            )
            return
        self._matvec_f64(p_dev, q_dev)
        self._dot_to_slot(p_dev, q_dev, slot)

    def _dot_f64(self, a: Any, b: Any) -> float:
        wp.launch(
            dot_stride_kernel,
            dim=self.threads,
            inputs=[a, b, self.node_count, self.threads, self.partial],
            device=self.device,
        )
        wp.launch(
            reduce_stage_kernel,
            dim=self.groups,
            inputs=[self.partial, self.threads, REDUCTION_GROUP, self.stage],
            device=self.device,
        )
        wp.launch(
            final_sum_kernel,
            dim=1,
            inputs=[self.stage, self.groups, self.scalar, 0],
            device=self.device,
        )
        return float(self.scalar.numpy()[0])

    def _matvec_f64(self, x_dev: Any, out_dev: Any) -> None:
        wp.launch(
            matvec_kernel,
            dim=self.node_count,
            inputs=[x_dev, self.unknown, self.d_cond_r, self.d_cond_z, self.nr, self.nz, out_dev],
            device=self.device,
        )

    def _update_operator_device_sequence(self) -> None:
        wp.launch(ecsim_mg_zero_slot_kernel, dim=1, inputs=[self.d_scalars, 7], device=self.device)
        wp.launch(
            ecsim_mg_max_diag_kernel,
            dim=self.node_count,
            inputs=[self.d_cond_r, self.d_cond_z, self.unknown, self.nr, self.nz, self.d_scalars, 7],
            device=self.device,
        )
        lvl0 = self.levels[0]
        wp.launch(
            ecsim_mg_update_level0_f32_dev_kernel,
            dim=self.node_count,
            inputs=[
                self.d_cond_r,
                self.d_cond_z,
                self.unknown,
                self.nr,
                self.nz,
                self.d_scalars,
                7,
                lvl0.diag,
                lvl0.inv_diag,
                lvl0.a_e,
                lvl0.a_n,
            ],
            device=self.device,
        )
        for depth in range(len(self.levels) - 1):
            fine = self.levels[depth]
            coarse = self.levels[depth + 1]
            if self._cuda_mg is not None:
                self._cuda_mg.galerkin_f32(fine, coarse, is_5pt=(depth == 0))
            else:
                wp.launch(
                    ecsim_mg_galerkin_f32_kernel,
                    dim=coarse.count,
                    inputs=[
                        fine.ni,
                        fine.nj,
                        fine.active,
                        fine.diag,
                        fine.a_e,
                        fine.a_n,
                        fine.a_ne,
                        fine.a_nw,
                        fine.r_idx,
                        fine.r_w,
                        fine.p_idx,
                        fine.p_w,
                        coarse.active,
                        coarse.nj,
                        coarse.diag,
                        coarse.inv_diag,
                        coarse.a_e,
                        coarse.a_n,
                        coarse.a_ne,
                        coarse.a_nw,
                    ],
                    device=self.device,
                )

    def update_operator_device(self, d_cond_r: Any, d_cond_z: Any) -> None:
        """Zero-sync on-device operator update (rebuilds level-0 and Galerkin coarse stencils on GPU)."""

        if d_cond_r is not self.d_cond_r:
            wp.copy(self.d_cond_r, d_cond_r)
        if d_cond_z is not self.d_cond_z:
            wp.copy(self.d_cond_z, d_cond_z)
        if self.use_graph:
            if self._update_graph is None:
                self._update_operator_device_sequence()
                wp.synchronize_device(self.device)
                with wp.ScopedCapture(device=self.device) as cap:
                    self._update_operator_device_sequence()
                self._update_graph = cap.graph
            wp.capture_launch(self._update_graph)
        else:
            self._update_operator_device_sequence()

    def update_operator(self, cond_r_eff: np.ndarray | Any, cond_z_eff: np.ndarray | Any) -> None:
        """Upload new FP64 conductances, update FP32 level-0 and Galerkin coarse stencils on device."""

        if hasattr(cond_r_eff, "numpy"):
            cr_np = np.asarray(cond_r_eff.numpy(), dtype=np.float64).reshape(self.masks.cond_r.shape)
            wp.copy(self.d_cond_r, cond_r_eff)
        else:
            cr_np = np.ascontiguousarray(cond_r_eff, dtype=np.float64)
            wp.copy(self.d_cond_r, wp.array(cr_np.ravel(), dtype=wp.float64, device=self.device))

        if hasattr(cond_z_eff, "numpy"):
            cz_np = np.asarray(cond_z_eff.numpy(), dtype=np.float64).reshape(self.masks.cond_z.shape)
            wp.copy(self.d_cond_z, cond_z_eff)
        else:
            cz_np = np.ascontiguousarray(cond_z_eff, dtype=np.float64)
            wp.copy(self.d_cond_z, wp.array(cz_np.ravel(), dtype=wp.float64, device=self.device))

        if cr_np.shape != self.masks.cond_r.shape or cz_np.shape != self.masks.cond_z.shape:
            raise PIC2DValidationError("effective conductance arrays have the wrong shape")

        diag = np.zeros(self.masks.grid.node_shape, dtype=np.float64)
        diag[:-1, :] += cr_np
        diag[1:, :] += cr_np
        diag[:, :-1] += cz_np
        diag[:, 1:] += cz_np
        u_diag = diag[self.unknown_mask]
        if u_diag.size == 0 or not np.all(u_diag > 0.0) or not np.isfinite(u_diag).all():
            raise PIC2DValidationError("effective Poisson diagonal must be finite and positive on unknowns")
        self.op_scale = float(u_diag.max())
        inv_scale = 1.0 / self.op_scale

        lvl0 = self.levels[0]
        wp.launch(
            ecsim_mg_update_level0_f32_kernel,
            dim=self.node_count,
            inputs=[
                self.d_cond_r,
                self.d_cond_z,
                self.unknown,
                self.nr,
                self.nz,
                inv_scale,
                lvl0.diag,
                lvl0.inv_diag,
                lvl0.a_e,
                lvl0.a_n,
            ],
            device=self.device,
        )

        # Update coarse Galerkin operators directly on device in FP32
        for depth in range(len(self.levels) - 1):
            fine = self.levels[depth]
            coarse = self.levels[depth + 1]
            if self._cuda_mg is not None:
                self._cuda_mg.galerkin_f32(fine, coarse, is_5pt=(depth == 0))
            else:
                wp.launch(
                    ecsim_mg_galerkin_f32_kernel,
                    dim=coarse.count,
                    inputs=[
                        fine.ni,
                        fine.nj,
                        fine.active,
                        fine.diag,
                        fine.a_e,
                        fine.a_n,
                        fine.a_ne,
                        fine.a_nw,
                        fine.r_idx,
                        fine.r_w,
                        fine.p_idx,
                        fine.p_w,
                        coarse.active,
                        coarse.nj,
                        coarse.diag,
                        coarse.inv_diag,
                        coarse.a_e,
                        coarse.a_n,
                        coarse.a_ne,
                        coarse.a_nw,
                    ],
                    device=self.device,
                )

        # Invert tiny coarsest level (<= 512 unknowns) on host in FP64 and upload transposed FP32 inverse
        coarsest = self.levels[-1]
        ni_c, nj_c = coarsest.ni, coarsest.nj
        c_diag = coarsest.diag.numpy().reshape(ni_c, nj_c).astype(np.float64)
        c_ae = coarsest.a_e.numpy().reshape(ni_c, nj_c).astype(np.float64)
        c_an = coarsest.a_n.numpy().reshape(ni_c, nj_c).astype(np.float64)
        c_ane = coarsest.a_ne.numpy().reshape(ni_c, nj_c).astype(np.float64)
        c_anw = coarsest.a_nw.numpy().reshape(ni_c, nj_c).astype(np.float64)

        coef_c = np.zeros((ni_c, nj_c, 9), dtype=np.float64)
        coef_c[..., DIAGONAL_SLOT] = c_diag
        coef_c[:, :-1, 5] = c_ae[:, :-1]
        coef_c[:, 1:, 3] = c_ae[:, :-1]
        coef_c[:-1, :, 7] = c_an[:-1, :]
        coef_c[1:, :, 1] = c_an[:-1, :]
        coef_c[:-1, :-1, 8] = c_ane[:-1, :-1]
        coef_c[1:, 1:, 0] = c_ane[:-1, :-1]
        coef_c[:-1, 1:, 6] = c_anw[:-1, 1:]
        coef_c[1:, :-1, 2] = c_anw[:-1, 1:]

        _, inv_f64 = _invert_coarsest(
            self.hierarchy.levels[-1].active, self._coarsest_nbr, coef_c.reshape(ni_c * nj_c, 9)
        )
        inv_t_f32 = np.ascontiguousarray(inv_f64.T, dtype=np.float32).ravel()
        wp.copy(self.coarsest_inv_t, wp.array(inv_t_f32, dtype=wp.float32, device=self.device))

    def _smooth_f32(self, depth: int, reverse: bool) -> None:
        lvl = self.levels[depth]
        if self.config.smoother == "rbgs":
            omega = float(self.config.gs_omega)
            if depth == 0:
                colors = (1, 0) if reverse else (0, 1)
                if self._cuda_mg is not None:
                    for c in colors:
                        self._cuda_mg.rbgs_5pt_f32(lvl, omega, c)
                else:
                    for c in colors:
                        wp.launch(
                            ecsim_mg_rbgs_5pt_f32_kernel,
                            dim=lvl.count,
                            inputs=[lvl.x, lvl.b, lvl.active, lvl.ni, lvl.nj, lvl.inv_diag, lvl.a_e, lvl.a_n, omega, c],
                            device=self.device,
                        )
            else:
                colors = (3, 2, 1, 0) if reverse else (0, 1, 2, 3)
                for c in colors:
                    wp.launch(
                        ecsim_mg_gs4_9pt_f32_kernel,
                        dim=lvl.count,
                        inputs=[
                            lvl.x,
                            lvl.b,
                            lvl.active,
                            lvl.ni,
                            lvl.nj,
                            lvl.inv_diag,
                            lvl.a_e,
                            lvl.a_n,
                            lvl.a_ne,
                            lvl.a_nw,
                            omega,
                            c,
                        ],
                        device=self.device,
                    )
        else:
            omega = float(self.config.jacobi_omega)
            wp.launch(
                ecsim_mg_jacobi_f32_kernel,
                dim=lvl.count,
                inputs=[
                    lvl.x,
                    lvl.b,
                    lvl.active,
                    lvl.ni,
                    lvl.nj,
                    lvl.diag,
                    lvl.inv_diag,
                    lvl.a_e,
                    lvl.a_n,
                    lvl.a_ne,
                    lvl.a_nw,
                    omega,
                    lvl.t,
                ],
                device=self.device,
            )
            wp.copy(lvl.x, lvl.t)

    def _vcycle_device_f32(self, depth: int = 0) -> None:
        if self._vcycle_plan is not None and depth == self._vcycle_plan.start_depth:
            self._cuda_mg.vcycle_persistent(
                self._vcycle_plan,
                pre_sweeps=int(self.config.pre_sweeps),
                post_sweeps=int(self.config.post_sweeps),
                gs_omega=float(self.config.gs_omega),
                coarsest_half_sweeps=max(1, self.coarsest_gs_sweeps // 2),
                fused_io=False,
            )
            return
        lvl = self.levels[depth]
        if depth == len(self.levels) - 1:
            if self.device_coarsest:
                half = max(1, self.coarsest_gs_sweeps // 2)
                if self._cuda_mg is not None and lvl.count <= 512:
                    self._cuda_mg.coarsest_sgs4_smem(lvl, half)
                else:
                    wp.launch(
                        ecsim_mg_coarsest_sgs_f32_kernel,
                        dim=1,
                        inputs=[
                            lvl.x,
                            lvl.b,
                            lvl.active,
                            lvl.ni,
                            lvl.nj,
                            lvl.inv_diag,
                            lvl.a_e,
                            lvl.a_n,
                            lvl.a_ne,
                            lvl.a_nw,
                            half,
                        ],
                        device=self.device,
                    )
            else:
                wp.launch(
                    ecsim_mg_dense_f32_kernel,
                    dim=self.coarsest_count,
                    inputs=[self.coarsest_inv_t, self.coarsest_gather, self.coarsest_count, lvl.b, lvl.x],
                    device=self.device,
                )
            return

        coarse = self.levels[depth + 1]
        use_fused_l0 = (
            self.fuse_l0
            and self._cuda_mg is not None
            and depth == 0
            and self.config.smoother == "rbgs"
        )
        if use_fused_l0:
            omega = float(self.config.gs_omega)
            l0_in_t = False
            if self.config.pre_sweeps >= 1:
                for _ in range(self.config.pre_sweeps - 1):
                    self._smooth_f32(0, reverse=False)
                self._cuda_mg.rbgs_5pt_f32(lvl, omega, 0)
                if self.config.post_sweeps >= 1:
                    self._cuda_mg.l0_black_residual_restrict(
                        lvl, coarse, omega, x_in=lvl.x, x_out=lvl.t
                    )
                    l0_in_t = True
                elif omega == 1.0:
                    self._cuda_mg.l0_black_residual_restrict(
                        lvl, coarse, omega, x_in=lvl.x, x_out=lvl.x
                    )
                else:
                    self._cuda_mg.l0_black_residual_restrict(
                        lvl, coarse, omega, x_in=lvl.x, x_out=lvl.t
                    )
                    wp.copy(lvl.x, lvl.t)
            else:
                wp.launch(
                    ecsim_mg_restrict_f32_kernel,
                    dim=coarse.count,
                    inputs=[
                        lvl.x,
                        lvl.b,
                        lvl.active,
                        lvl.ni,
                        lvl.nj,
                        lvl.diag,
                        lvl.a_e,
                        lvl.a_n,
                        lvl.a_ne,
                        lvl.a_nw,
                        lvl.r_idx,
                        lvl.r_w,
                        coarse.b,
                        coarse.x,
                    ],
                    device=self.device,
                )

            self._vcycle_device_f32(depth + 1)

            if self.config.post_sweeps >= 1:
                if not l0_in_t:
                    wp.copy(lvl.t, lvl.x)
                # Symmetric reverse post-smooth on L0 runs color=1 (Black) then color=0 (Red)
                self._cuda_mg.l0_prolong_add_red(
                    lvl, coarse, omega, color=1, x_in=lvl.t, x_out=lvl.x
                )
                self._cuda_mg.rbgs_5pt_f32(lvl, omega, 0)
                for _ in range(self.config.post_sweeps - 1):
                    self._smooth_f32(0, reverse=True)
            else:
                wp.launch(
                    ecsim_mg_prolong_f32_kernel,
                    dim=lvl.count,
                    inputs=[coarse.x, lvl.p_idx, lvl.p_w, lvl.active, lvl.x],
                    device=self.device,
                )
            return

        use_smem_smooth = (
            self._cuda_mg is not None
            and depth > 0
            and lvl.count <= 512
            and self.config.smoother == "rbgs"
        )
        if use_smem_smooth:
            if self.config.pre_sweeps > 0:
                self._cuda_mg.smooth4_smem(lvl, float(self.config.gs_omega), int(self.config.pre_sweeps), False)
        else:
            for _ in range(self.config.pre_sweeps):
                self._smooth_f32(depth, reverse=False)

        wp.launch(
            ecsim_mg_restrict_f32_kernel,
            dim=coarse.count,
            inputs=[
                lvl.x,
                lvl.b,
                lvl.active,
                lvl.ni,
                lvl.nj,
                lvl.diag,
                lvl.a_e,
                lvl.a_n,
                lvl.a_ne,
                lvl.a_nw,
                lvl.r_idx,
                lvl.r_w,
                coarse.b,
                coarse.x,
            ],
            device=self.device,
        )
        self._vcycle_device_f32(depth + 1)
        wp.launch(
            ecsim_mg_prolong_f32_kernel,
            dim=lvl.count,
            inputs=[coarse.x, lvl.p_idx, lvl.p_w, lvl.active, lvl.x],
            device=self.device,
        )
        if use_smem_smooth:
            if self.config.post_sweeps > 0:
                self._cuda_mg.smooth4_smem(lvl, float(self.config.gs_omega), int(self.config.post_sweeps), True)
        else:
            for _ in range(self.config.post_sweeps):
                self._smooth_f32(depth, reverse=True)

    def _run_vcycle_f32(self) -> None:
        if self.use_graph:
            if self._vcycle_graph is None:
                self._vcycle_device_f32(0)
                wp.synchronize_device(self.device)
                with wp.ScopedCapture(device=self.device) as cap:
                    self._vcycle_device_f32(0)
                self._vcycle_graph = cap.graph
            wp.capture_launch(self._vcycle_graph)
        else:
            self._vcycle_device_f32(0)

    def _precondition_from_slot_raw(self, r_f64: Any, z_f64: Any, rr_slot: int, *, rz_slot: int = -1) -> None:
        """Apply one FP32 V-cycle using device-resident ``d_scalars[rr_slot]`` and ``d_scalars[7]`` (capturable)."""

        if self._vcycle_plan is not None and self._vcycle_plan.start_depth == 0:
            self._cuda_mg.vcycle_persistent(
                self._vcycle_plan,
                pre_sweeps=int(self.config.pre_sweeps),
                post_sweeps=int(self.config.post_sweeps),
                gs_omega=float(self.config.gs_omega),
                coarsest_half_sweeps=max(1, self.coarsest_gs_sweeps // 2),
                fused_io=True,
                r_f64=r_f64,
                z_f64=z_f64,
                scalars=self.d_scalars,
                rr_slot=rr_slot,
                op_scale_slot=7,
                rz_slot=rz_slot,
            )
            return
        lvl0 = self.levels[0]
        wp.launch(
            ecsim_mg_scale_f64_to_f32_dev_kernel,
            dim=self.node_count,
            inputs=[r_f64, self.unknown, self.d_scalars, rr_slot, lvl0.b, lvl0.x],
            device=self.device,
        )
        self._vcycle_device_f32(0)
        wp.launch(
            ecsim_mg_unscale_f32_to_f64_dev_kernel,
            dim=self.node_count,
            inputs=[lvl0.x, self.unknown, self.d_scalars, rr_slot, 7, z_f64],
            device=self.device,
        )
        if rz_slot >= 0:
            self._dot_to_slot(r_f64, z_f64, rz_slot)

    def precondition_device(self, r_f64: Any, z_f64: Any, r_norm: float) -> None:
        """Apply one dynamically-scaled FP32 V-cycle on device: ``z_f64 = M_f32^-1 r_f64``."""

        if r_norm <= 0.0 or not isfinite(r_norm):
            z_f64.zero_()
            return
        lvl0 = self.levels[0]
        wp.launch(
            ecsim_mg_scale_f64_to_f32_kernel,
            dim=self.node_count,
            inputs=[r_f64, self.unknown, 1.0 / r_norm, lvl0.b, lvl0.x],
            device=self.device,
        )
        self._run_vcycle_f32()
        wp.launch(
            ecsim_mg_unscale_f32_to_f64_kernel,
            dim=self.node_count,
            inputs=[lvl0.x, self.unknown, r_norm / self.op_scale, z_f64],
            device=self.device,
        )

    def _init_pcg_sequence(self) -> None:
        wp.launch(ecsim_mg_zero_slot_kernel, dim=1, inputs=[self.d_scalars, 1], device=self.device)
        self._dot_to_slot(self.d_rhs, self.d_rhs, 6)
        self._matvec_f64(self.d_x, self.d_ax)
        wp.launch(
            ecsim_mg_sub_f64_kernel,
            dim=self.node_count,
            inputs=[self.d_rhs, self.d_ax, self.unknown, self.d_r],
            device=self.device,
        )
        self._dot_to_slot(self.d_r, self.d_r, 5)
        self._precondition_from_slot_raw(self.d_r, self.d_z, 5, rz_slot=0)
        wp.copy(self.d_p, self.d_z)

    def _fixed_pcg_sequence(self, n_iters: int) -> None:
        """Issue ``n_iters`` graph-capturable MG-PCG iterations (skips unused final V-cycle)."""

        count = max(1, int(n_iters))
        for k in range(count):
            self._matvec_and_dot_to_slot(self.d_p, self.d_q, 1)
            wp.launch(ecsim_mg_pcg_alpha_kernel, dim=1, inputs=[self.d_scalars], device=self.device)
            wp.launch(
                ecsim_mg_pcg_xr_update_kernel,
                dim=self.node_count,
                inputs=[self.d_x, self.d_r, self.d_p, self.d_q, self.unknown, self.d_scalars],
                device=self.device,
            )
            if k + 1 < count:
                self._dot_to_slot(self.d_r, self.d_r, 5)
                self._precondition_from_slot_raw(self.d_r, self.d_z, 5, rz_slot=4)
                wp.launch(ecsim_mg_pcg_beta_kernel, dim=1, inputs=[self.d_scalars], device=self.device)
                wp.launch(
                    ecsim_mg_pcg_dir_kernel,
                    dim=self.node_count,
                    inputs=[self.d_p, self.d_z, self.unknown, self.d_scalars],
                    device=self.device,
                )

    def _queue_true_residual_sequence(self) -> None:
        """Compute exact FP64 ``||b - A x||_2^2`` into ``d_scalars[5]`` on device."""

        self._matvec_f64(self.d_x, self.d_ax)
        wp.launch(
            ecsim_mg_sub_f64_kernel,
            dim=self.node_count,
            inputs=[self.d_rhs, self.d_ax, self.unknown, self.d_r],
            device=self.device,
        )
        self._dot_to_slot(self.d_r, self.d_r, 5)

    def _pcg_block_sequence(self) -> None:
        for _ in range(self.block_iterations):
            self._matvec_and_dot_to_slot(self.d_p, self.d_q, 1)
            wp.launch(ecsim_mg_pcg_alpha_kernel, dim=1, inputs=[self.d_scalars], device=self.device)
            wp.launch(
                ecsim_mg_pcg_xr_update_kernel,
                dim=self.node_count,
                inputs=[self.d_x, self.d_r, self.d_p, self.d_q, self.unknown, self.d_scalars],
                device=self.device,
            )
            self._dot_to_slot(self.d_r, self.d_r, 5)
            self._precondition_from_slot_raw(self.d_r, self.d_z, 5, rz_slot=4)
            wp.launch(ecsim_mg_pcg_beta_kernel, dim=1, inputs=[self.d_scalars], device=self.device)
            wp.launch(
                ecsim_mg_pcg_dir_kernel,
                dim=self.node_count,
                inputs=[self.d_p, self.d_z, self.unknown, self.d_scalars],
                device=self.device,
            )

    def _run_init_pcg(self) -> None:
        if self.use_graph:
            if self._init_pcg_graph is None:
                self._init_pcg_sequence()
                wp.synchronize_device(self.device)
                with wp.ScopedCapture(device=self.device) as cap:
                    self._init_pcg_sequence()
                self._init_pcg_graph = cap.graph
            wp.capture_launch(self._init_pcg_graph)
        else:
            self._init_pcg_sequence()

    def _run_pcg_block(self) -> None:
        if self.use_graph:
            if self._pcg_block_graph is None:
                self._pcg_block_sequence()
                wp.synchronize_device(self.device)
                with wp.ScopedCapture(device=self.device) as cap:
                    self._pcg_block_sequence()
                self._pcg_block_graph = cap.graph
            wp.capture_launch(self._pcg_block_graph)
        else:
            self._pcg_block_sequence()

    def solve_device(
        self,
        d_source: Any,
        d_boundary: Any,
        d_phi_out: Any,
        *,
        warm_start: bool = True,
    ) -> tuple[int, float, float]:
        """Zero-host-sync-per-iteration CUDA-graphed MG-PCG solve on device arrays.

        Assumes ``update_operator_device(d_cond_r, d_cond_z)`` has already been called.
        Writes the full potential (interior + Dirichlet boundary) into ``d_phi_out``
        and keeps ``self.d_x`` as the warm start for subsequent steps.
        Returns ``(iterations, true_residual, tolerance)``.
        """

        if not warm_start:
            self.d_x.zero_()
        wp.launch(
            ecsim_mg_matvec_all_kernel,
            dim=self.node_count,
            inputs=[d_boundary, self.d_cond_r, self.d_cond_z, self.nr, self.nz, self.d_ax],
            device=self.device,
        )
        wp.launch(
            ecsim_mg_rhs_with_boundary_kernel,
            dim=self.node_count,
            inputs=[d_source, self.d_ax, self.unknown, self.d_rhs],
            device=self.device,
        )
        self._run_init_pcg()
        scalars = self.d_scalars.numpy()
        rhs_norm = sqrt(max(float(scalars[6]), 0.0))
        tolerance = max(self.config.absolute_tolerance, self.config.relative_tolerance * rhs_norm)
        true_res = sqrt(max(float(scalars[5]), 0.0))
        iterations = 0
        restarts = 0
        while true_res > tolerance and iterations < self.config.max_iterations and restarts <= 3:
            self._run_pcg_block()
            iterations += self.block_iterations
            rr_val = float(self.d_scalars.numpy()[5])
            recurrence = sqrt(max(rr_val, 0.0))
            if not isfinite(recurrence):
                raise PIC2DConvergenceError("WarpECsimMG device PCG residual became nonfinite")
            if recurrence <= tolerance or iterations >= self.config.max_iterations:
                # Recompute exact true residual from d_x (also restarts CG direction if needed)
                self._run_init_pcg()
                true_res = sqrt(max(float(self.d_scalars.numpy()[5]), 0.0))
                restarts += 1
        if not isfinite(true_res) or true_res > tolerance:
            raise PIC2DConvergenceError(
                f"WarpECsimMG solve_device failed to converge: iters={iterations}, res={true_res:.3e}, tol={tolerance:.3e}"
            )
        wp.launch(
            apply_dirichlet_kernel,
            dim=self.node_count,
            inputs=[self.d_x, d_boundary, self.unknown, d_phi_out],
            device=self.device,
        )
        return iterations, true_res, tolerance

    def solve(
        self,
        rhs_f64: np.ndarray,
        cond_r_eff: np.ndarray,
        cond_z_eff: np.ndarray,
        initial_phi: np.ndarray | None = None,
        *,
        potentials: BoundaryPotentials | None = None,
    ) -> PoissonResult2D:
        """Solve the FP64 variable-coefficient system on the Warp device."""

        rhs_in = np.asarray(rhs_f64, dtype=np.float64)
        if rhs_in.shape != self.masks.grid.node_shape or not np.isfinite(rhs_in).all():
            raise PIC2DValidationError("rhs_f64 has the wrong shape or is nonfinite")
        self.update_operator(cond_r_eff, cond_z_eff)

        cr_np = np.asarray(cond_r_eff.numpy(), dtype=np.float64).reshape(self.masks.cond_r.shape) if hasattr(cond_r_eff, "numpy") else np.asarray(cond_r_eff, dtype=np.float64)
        cz_np = np.asarray(cond_z_eff.numpy(), dtype=np.float64).reshape(self.masks.cond_z.shape) if hasattr(cond_z_eff, "numpy") else np.asarray(cond_z_eff, dtype=np.float64)

        if potentials is not None:
            boundary = boundary_potential_array(self.masks, potentials)
            rhs_np = rhs_in - apply_operator_conductances(cr_np, cz_np, boundary)
            rhs_np[~self.unknown_mask] = 0.0
        else:
            boundary = np.zeros(self.masks.grid.node_shape, dtype=np.float64)
            rhs_np = np.where(self.unknown_mask, rhs_in, 0.0)

        wp.copy(self.d_rhs, wp.array(np.ascontiguousarray(rhs_np.ravel(), dtype=np.float64), dtype=wp.float64, device=self.device))
        wp.copy(self.d_boundary, wp.array(np.ascontiguousarray(boundary.ravel(), dtype=np.float64), dtype=wp.float64, device=self.device))

        if initial_phi is not None:
            init = np.asarray(initial_phi, dtype=np.float64)
            if init.shape != rhs_np.shape or not np.isfinite(init).all():
                raise PIC2DValidationError("initial_phi has the wrong shape or is nonfinite")
            x0 = np.where(self.unknown_mask, init, 0.0)
            wp.copy(self.d_x, wp.array(np.ascontiguousarray(x0.ravel(), dtype=np.float64), dtype=wp.float64, device=self.device))
        else:
            self.d_x.zero_()

        rhs_norm = sqrt(max(self._dot_f64(self.d_rhs, self.d_rhs), 0.0))
        tolerance = max(self.config.absolute_tolerance, self.config.relative_tolerance * rhs_norm)

        self._matvec_f64(self.d_x, self.d_ax)
        wp.launch(
            ecsim_mg_sub_f64_kernel,
            dim=self.node_count,
            inputs=[self.d_rhs, self.d_ax, self.unknown, self.d_r],
            device=self.device,
        )
        initial_norm = sqrt(max(self._dot_f64(self.d_r, self.d_r), 0.0))
        true_residual = initial_norm
        final_norm = initial_norm
        iterations = 0

        if self.config.solver_mode == "defect_correction":
            while true_residual > tolerance and iterations < self.config.max_iterations:
                iterations += 1
                self.precondition_device(self.d_r, self.d_z, true_residual)
                wp.launch(
                    ecsim_mg_axpy_f64_kernel,
                    dim=self.node_count,
                    inputs=[self.d_x, 1.0, self.d_z],
                    device=self.device,
                )
                self._matvec_f64(self.d_x, self.d_ax)
                wp.launch(
                    ecsim_mg_sub_f64_kernel,
                    dim=self.node_count,
                    inputs=[self.d_rhs, self.d_ax, self.unknown, self.d_r],
                    device=self.device,
                )
                true_residual = sqrt(max(self._dot_f64(self.d_r, self.d_r), 0.0))
                final_norm = true_residual
        else:
            window = self.config.fcg_window
            ring = self._ring
            restarts = 0
            while true_residual > tolerance and iterations < self.config.max_iterations and restarts <= 3:
                hist_len = 0
                d_hist: list[float] = []
                cur_norm = true_residual
                while iterations < self.config.max_iterations:
                    iterations += 1
                    self.precondition_device(self.d_r, self.d_z, cur_norm)
                    slot = hist_len % ring
                    p_cur = self._p_bufs[slot]
                    q_cur = self._q_bufs[slot]
                    wp.copy(p_cur, self.d_z)
                    active_hist = min(hist_len, window)
                    for h in range(active_hist):
                        idx = (hist_len - active_hist + h) % ring
                        beta = -self._dot_f64(self.d_z, self._q_bufs[idx]) / d_hist[h]
                        wp.launch(
                            ecsim_mg_axpy_f64_kernel,
                            dim=self.node_count,
                            inputs=[p_cur, beta, self._p_bufs[idx]],
                            device=self.device,
                        )
                    self._matvec_f64(p_cur, q_cur)
                    denom = self._dot_f64(p_cur, q_cur)
                    if not isfinite(denom) or denom <= 0.0:
                        wp.copy(p_cur, self.d_z)
                        self._matvec_f64(p_cur, q_cur)
                        denom = self._dot_f64(p_cur, q_cur)
                        if not isfinite(denom) or denom <= 0.0:
                            raise PIC2DConvergenceError("WarpECsimMG FCG lost positive definiteness")
                        hist_len = 0
                        d_hist.clear()
                    alpha = self._dot_f64(p_cur, self.d_r) / denom
                    wp.launch(
                        ecsim_mg_axpy_f64_kernel,
                        dim=self.node_count,
                        inputs=[self.d_x, alpha, p_cur],
                        device=self.device,
                    )
                    wp.launch(
                        ecsim_mg_axpy_f64_kernel,
                        dim=self.node_count,
                        inputs=[self.d_r, -alpha, q_cur],
                        device=self.device,
                    )
                    cur_norm = sqrt(max(self._dot_f64(self.d_r, self.d_r), 0.0))
                    final_norm = cur_norm
                    if not isfinite(final_norm):
                        raise PIC2DConvergenceError("WarpECsimMG residual became nonfinite")
                    if final_norm <= tolerance:
                        break
                    hist_len += 1
                    d_hist.append(denom)
                    if len(d_hist) > window:
                        d_hist.pop(0)
                self._matvec_f64(self.d_x, self.d_ax)
                wp.launch(
                    ecsim_mg_sub_f64_kernel,
                    dim=self.node_count,
                    inputs=[self.d_rhs, self.d_ax, self.unknown, self.d_r],
                    device=self.device,
                )
                true_residual = sqrt(max(self._dot_f64(self.d_r, self.d_r), 0.0))
                restarts += 1

        converged = isfinite(true_residual) and true_residual <= tolerance
        diagnostics = PoissonDiagnostics2D(
            bool(converged), iterations, initial_norm, final_norm, true_residual, tolerance, rhs_norm
        )
        if not converged:
            raise PIC2DConvergenceError(
                f"WarpECsimMG did not meet its residual contract: {diagnostics.to_dict()}"
            )
        wp.launch(
            apply_dirichlet_kernel,
            dim=self.node_count,
            inputs=[self.d_x, self.d_boundary, self.unknown, self.d_phi],
            device=self.device,
        )
        phi = self.d_phi.numpy().reshape(self.masks.grid.node_shape).copy()
        if not np.isfinite(phi).all():
            raise PIC2DConvergenceError("WarpECsimMG potential is nonfinite")
        return PoissonResult2D(phi, diagnostics)

    def solve_modified(
        self,
        node_charge_c: np.ndarray,
        potentials: BoundaryPotentials,
        chi_node: np.ndarray,
        *,
        initial_phi_v: np.ndarray | None = None,
    ) -> PoissonResult2D:
        """Drop-in Warp counterpart to ``Poisson2D.solve_modified``."""

        cond_r_eff, cond_z_eff, _ = modified_conductances(self.masks, chi_node)
        return self.solve(
            node_charge_c, cond_r_eff, cond_z_eff, initial_phi=initial_phi_v, potentials=potentials
        )


__all__ = [
    "ECsimMGConfig",
    "MixedPrecisionECsimMG",
    "WarpECsimMG",
]
