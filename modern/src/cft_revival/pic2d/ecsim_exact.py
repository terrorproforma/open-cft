"""Full Exact Energy-Conserving Semi-Implicit PIC (Full ECsim) in 2D cylindrical (r, z).

Implements the exact energy-conserving implicit-midpoint / particle mass-matrix
formulation of Lapenta (2017, JCP 334:349-366) / Chen & Chacon / Barnes (2021) /
Marks & Gorodetsky (2025) on the cylindrical axisymmetric finite-volume mesh of
``mesh.py`` and ``poisson.py``.

Mathematical Formulation & Exact Conservation Proof
---------------------------------------------------
Let ``A_vac`` be the symmetric positive definite cylindrical finite-volume
vacuum Laplacian (``poisson.apply_operator``, units of Farads).  For each
particle ``p`` at ``x_p^n = (r_p^n, z_p^n)`` in cell ``(i, j)`` with unit-cell
coordinates ``(s, t)``, the Lewis (1970) energy-conserving electric field
``E_p(phi) = -G_p phi`` is the exact negative gradient of the bilinear potential
``phi_h``, where ``G_p in R^{2 x N_nodes}`` is supported on the four cell
corners and satisfies ``G_p 1 = 0`` identically.

With poloidal magnetic field ``B_p = (B_r, 0, B_z)``, define the half-step
cyclotron vector ``beta_p = (q_p dt / (2 m_p)) B_p`` and exact implicit-midpoint
inverse rotation matrix::

    alpha_p = (1 / (1 + |beta_p|^2)) * (I - [beta_p]_x + beta_p beta_p^T)

where ``(-[beta_p]_x) u = u x beta_p``.  The implicit-midpoint velocity update

    (v_p^{n+1} - v_p^n) / dt = (q_p / m_p) (E_p^{n+theta} + v_bar_p x B_p),
    v_bar_p = (v_p^n + v_p^{n+1}) / 2

solves linearly without nonlinear iteration to::

    v_bar_p = v_hat_p + (q_p dt / (2 m_p)) alpha_p E_p^{n+theta},
    v_hat_p = alpha_p v_p^n,    v_p^{n+1} = 2 v_bar_p - v_p^n.

Because ``B_theta = 0``, the ``(r, z)`` sub-block ``alpha_{p,(r,z)}`` is strictly
symmetric positive definite with eigenvalues ``1`` and ``1 / (1 + |beta_p|^2)``.
Coupling the midpoint current divergence ``G_p^T v_bar_{p,(r,z)}`` to the
discrete Gauss-Ampere law

    A_vac (phi^{n+1} - phi^n) = dt * sum_p q_p W_p G_p^T v_bar_{p,(r,z)}

with ``phi^{n+theta} = (1 - theta) phi^n + theta phi^{n+1}`` yields the strictly
SPD linear system on unknown nodes::

    (A_vac + M_imp) phi^{n+theta} = A_vac phi^n + theta * dt * sum_p q_p W_p G_p^T v_hat_{p,(r,z)}

where the exact symmetric positive semi-definite particle mass matrix is::

    M_imp = (theta * dt^2 / 2) * sum_p (q_p^2 W_p / m_p) * G_p^T alpha_{p,(r,z)} G_p.

**Exact energy conservation (``theta = 0.5``):**
Since ``v_bar_p . (v_bar_p x B_p) = 0``, the exact kinetic energy change is

    Delta K = sum_p 0.5 m_p W_p (|v_p^{n+1}|^2 - |v_p^n|^2)
            = -dt * (phi^{n+1/2})^T sum_p q_p W_p G_p^T v_bar_{p,(r,z)},

and since ``A_vac`` is symmetric,

    Delta E_field = 0.5 (phi^{n+1})^T A_vac phi^{n+1} - 0.5 (phi^n)^T A_vac phi^n
                  = (phi^{n+1/2})^T A_vac (phi^{n+1} - phi^n).

Therefore for grounded electrodes (``phi_D = 0``) and energy-preserving
(reflecting / closed) boundaries::

    Delta (K + E_field) = (phi_u^{n+1/2})^T [A_vac (phi^{n+1} - phi^n)
                           - dt * sum_p q_p W_p G_p^T v_bar_{p,(r,z)}]_u = 0

to machine precision for arbitrary ``omega_pe * dt`` and ``dx / lambda_D``.
The meridional Cartesian position advance rotates ``(v_r^{n+1}, v_t^{n+1})``
orthogonally, preserving ``|v_p^{n+1}|^2`` to roundoff.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Any, Literal

import numpy as np

from .kernels import deposit_node_charge, gather_nodes
from .mesh import MeshMasks, cell_index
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
    Poisson2D,
    apply_operator,
    apply_operator_conductances,
    boundary_potential_array,
    field_energy_j,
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
from .warp_poisson_ecsim_mg import ECsimMGConfig, MixedPrecisionECsimMG, WarpECsimMG

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]


@dataclass(frozen=True, slots=True)
class ExactECsimConfig:
    """Configuration for exact energy-conserving semi-implicit PIC (Full ECsim)."""

    theta: float = 0.5
    relative_tolerance: float = 1.0e-11
    max_iterations: int = 500
    use_mass_matrix: bool = True
    absolute_tolerance: float = 0.0
    use_multigrid_preconditioner: bool = True
    fcg_window: int = 10
    boundary_mode: Literal["reflect", "absorb"] = "reflect"

    def __post_init__(self) -> None:
        if not isfinite(self.theta) or not (0.5 <= self.theta <= 1.0):
            raise PIC2DValidationError("theta must lie in [0.5, 1.0]")
        if not isfinite(self.relative_tolerance) or self.relative_tolerance <= 0.0:
            raise PIC2DValidationError("relative_tolerance must be finite and positive")
        if not isfinite(self.absolute_tolerance) or self.absolute_tolerance < 0.0:
            raise PIC2DValidationError("absolute_tolerance must be finite and non-negative")
        if self.max_iterations < 1:
            raise PIC2DValidationError("max_iterations must be >= 1")
        if not isinstance(self.use_mass_matrix, bool):
            raise PIC2DValidationError("use_mass_matrix must be a bool")
        if not isinstance(self.use_multigrid_preconditioner, bool):
            raise PIC2DValidationError("use_multigrid_preconditioner must be a bool")
        if self.fcg_window < 1:
            raise PIC2DValidationError("fcg_window must be >= 1")
        if self.boundary_mode not in ("reflect", "absorb"):
            raise PIC2DValidationError("boundary_mode must be 'reflect' or 'absorb'")


_DEFAULT_POTENTIALS = BoundaryPotentials(0.0, 0.0)
_DEFAULT_ECSIM_CONFIG = ExactECsimConfig()


@dataclass(frozen=True, slots=True)
class ExactECsimStepDiagnostics:
    """Per-step conservation and solver diagnostics for ``ExactECsimSolver2D``."""

    converged: bool
    iterations: int
    true_residual_l2: float
    rhs_l2: float
    tolerance: float
    kinetic_energy_j: float
    field_energy_j: float
    total_energy_j: float
    continuity_residual_l2: float
    gauss_residual_l2: float
    charge_conservation_error_c: float
    absorbed_count: int = 0


@dataclass(slots=True)
class _PreparedSpecies:
    """Cached per-particle geometry and Boris rotation tensors at ``x^n``."""

    species: Species2D
    particles: ParticleArrays
    i: np.ndarray
    j: np.ndarray
    s: np.ndarray
    t: np.ndarray
    gr00: np.ndarray
    gr10: np.ndarray
    gr01: np.ndarray
    gr11: np.ndarray
    gz00: np.ndarray
    gz10: np.ndarray
    gz01: np.ndarray
    gz11: np.ndarray
    alpha_rr: np.ndarray
    alpha_rt: np.ndarray
    alpha_rz: np.ndarray
    alpha_tr: np.ndarray
    alpha_tt: np.ndarray
    alpha_tz: np.ndarray
    alpha_zt: np.ndarray
    alpha_zz: np.ndarray
    vhat_r: np.ndarray
    vhat_t: np.ndarray
    vhat_z: np.ndarray
    mass_coeff: float  # (theta * dt^2 / 2) * (q^2 * W / m)
    half_kick: float   # q * dt / (2 * m)
    qw: float          # q * W


def nonrelativistic_kinetic_energy_j(species: Species2D, particles: ParticleArrays) -> float:
    """Exact quadratic kinetic energy ``sum_p 0.5 * m * W * |v_p|^2`` in joules."""

    return 0.5 * species.mass_kg * species.macro_weight * float(np.sum(particles.speed_squared()))


def boris_rotation_components(
    br_t: np.ndarray,
    bz_t: np.ndarray,
    charge_c: float,
    mass_kg: float,
    dt_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact implicit-midpoint inverse Boris matrix ``alpha_p = (I - [beta]_x + beta beta^T)/(1+|beta|^2)``.

    Returns ``(alpha_rr, alpha_rt, alpha_rz, alpha_tr, alpha_tt, alpha_tz, alpha_zt, alpha_zz)``
    (with ``alpha_zr == alpha_rz`` for poloidal ``B = (B_r, 0, B_z)``).
    The full orthogonal Boris rotation matrix is ``R(beta) = 2 * alpha - I``.
    """

    half_kick = charge_c * dt_s / (2.0 * mass_kg)
    beta_r = half_kick * br_t
    beta_z = half_kick * bz_t
    inv_denom = 1.0 / (1.0 + beta_r * beta_r + beta_z * beta_z)
    alpha_rr = (1.0 + beta_r * beta_r) * inv_denom
    alpha_rz = (beta_r * beta_z) * inv_denom
    alpha_zz = (1.0 + beta_z * beta_z) * inv_denom
    alpha_rt = beta_z * inv_denom
    alpha_tr = -beta_z * inv_denom
    alpha_tt = inv_denom
    alpha_tz = beta_r * inv_denom
    alpha_zt = -beta_r * inv_denom
    return alpha_rr, alpha_rt, alpha_rz, alpha_tr, alpha_tt, alpha_tz, alpha_zt, alpha_zz


def gradient_stencils(
    grid: Grid2D, r_m: np.ndarray, z_m: np.ndarray
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    """Compute cell indices, fractions, and 4-corner gradient weights ``G_p`` for ``E = -G_p phi``."""

    i, j, s, t = cell_index(grid, r_m, z_m)
    inv_dr = 1.0 / grid.dr_m
    inv_dz = 1.0 / grid.dz_m
    gr00 = -(1.0 - t) * inv_dr
    gr10 = (1.0 - t) * inv_dr
    gr01 = -t * inv_dr
    gr11 = t * inv_dr
    gz00 = -(1.0 - s) * inv_dz
    gz10 = -s * inv_dz
    gz01 = (1.0 - s) * inv_dz
    gz11 = s * inv_dz
    return i, j, s, t, gr00, gr10, gr01, gr11, gz00, gz10, gz01, gz11


def _reflect_cylindrical_positions(
    masks: MeshMasks,
    r_m: np.ndarray,
    z_m: np.ndarray,
    vr: np.ndarray,
    vt: np.ndarray,
    vz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Specularly reflect particles back into the plasma domain, preserving ``|v|^2`` exactly."""

    grid = masks.grid
    geom = grid.geometry
    z_min = geom.z_min_m
    z_max = geom.domain_z_max_m
    dr = grid.dr_m
    dz = grid.dz_m
    nz = grid.axial_cells
    eps_r = 1.0e-12 * dr
    eps_z = 1.0e-12 * dz

    r_out = r_m.copy()
    z_out = z_m.copy()
    vr_out = vr.copy()
    vz_out = vz.copy()

    # Fold axial excursions back into [z_min, z_max]
    for _ in range(8):
        low_z = z_out < z_min
        high_z = z_out > z_max
        if not (low_z.any() or high_z.any()):
            break
        if low_z.any():
            z_out[low_z] = 2.0 * z_min - z_out[low_z]
            vz_out[low_z] = -vz_out[low_z]
        if high_z.any():
            z_out[high_z] = 2.0 * z_max - z_out[high_z]
            vz_out[high_z] = -vz_out[high_z]
    z_out = np.clip(z_out, z_min + eps_z, z_max - eps_z)

    # Fold radial excursions back inside the local plasma wall radius
    for _ in range(8):
        j_col = np.clip(np.floor((z_out - z_min) / dz).astype(np.int64), 0, nz - 1)
        r_wall = (masks.top_plasma_cell[j_col] + 1) * dr
        over_r = r_out > r_wall
        under_r = r_out < 0.0
        if not (over_r.any() or under_r.any()):
            break
        if over_r.any():
            r_out[over_r] = 2.0 * r_wall[over_r] - r_out[over_r]
            vr_out[over_r] = -vr_out[over_r]
        if under_r.any():
            r_out[under_r] = -r_out[under_r]
            vr_out[under_r] = -vr_out[under_r]

    j_col = np.clip(np.floor((z_out - z_min) / dz).astype(np.int64), 0, nz - 1)
    r_wall = (masks.top_plasma_cell[j_col] + 1) * dr
    r_out = np.clip(r_out, 0.0, r_wall - eps_r)
    return r_out, z_out, vr_out, vt.copy(), vz_out


def _absorb_cylindrical_positions(
    masks: MeshMasks,
    r_m: np.ndarray,
    z_m: np.ndarray,
) -> np.ndarray:
    """Return boolean mask of particles that remain inside the plasma cells."""

    grid = masks.grid
    geom = grid.geometry
    inside = (z_m >= geom.z_min_m) & (z_m < geom.domain_z_max_m) & (r_m >= 0.0)
    if geom.has_plume:
        inside &= ~((z_m >= geom.z_max_m) & (r_m >= geom.max_radius_m))
    i = np.floor(r_m / grid.dr_m).astype(np.int64)
    j = np.clip(np.floor((z_m - geom.z_min_m) / grid.dz_m).astype(np.int64), 0, grid.axial_cells - 1)
    in_box = (i >= 0) & (i < grid.radial_cells)
    i_clip = np.clip(i, 0, grid.radial_cells - 1)
    inside &= in_box & masks.plasma_cell[i_clip, j]
    return inside


class ExactECsimSolver2D:
    """CPU NumPy reference solver for exact energy-conserving 2D cylindrical ECsim.

    Solves the strictly SPD mass-matrix system ``(A_vac + M_imp) phi^{n+theta} = rhs``
    using matrix-free FP64 Flexible PCG preconditioned by ``MixedPrecisionECsimMG``
    (or exact diagonal Jacobi-PCG), then pushes particles with the exact implicit
    midpoint update.
    """

    def __init__(
        self,
        masks: MeshMasks,
        potentials: BoundaryPotentials = _DEFAULT_POTENTIALS,
        config: ExactECsimConfig = _DEFAULT_ECSIM_CONFIG,
        *,
        b_r_t: np.ndarray | None = None,
        b_z_t: np.ndarray | None = None,
        mg_config: ECsimMGConfig | None = None,
    ) -> None:
        self.masks = masks
        self.potentials = potentials
        self.config = config
        self.unknown = masks.unknown_node
        self.boundary = boundary_potential_array(masks, potentials)
        shape = masks.grid.node_shape
        self.b_r_t = np.zeros(shape, dtype=np.float64) if b_r_t is None else np.ascontiguousarray(b_r_t, dtype=np.float64)
        self.b_z_t = np.zeros(shape, dtype=np.float64) if b_z_t is None else np.ascontiguousarray(b_z_t, dtype=np.float64)
        if self.b_r_t.shape != shape or self.b_z_t.shape != shape:
            raise PIC2DValidationError("magnetic field arrays must match masks.grid.node_shape")
        if not np.isfinite(self.b_r_t).all() or not np.isfinite(self.b_z_t).all():
            raise PIC2DValidationError("magnetic field arrays must be finite")

        self.mg_preconditioner: MixedPrecisionECsimMG | None = None
        if config.use_multigrid_preconditioner:
            self.mg_preconditioner = MixedPrecisionECsimMG(masks, mg_config or ECsimMGConfig())
        self._poisson = Poisson2D(masks)
        self.tracked_charge_c: np.ndarray | None = None

    def initialize_potential(
        self,
        species_particles: Sequence[tuple[Species2D, ParticleArrays]],
        *,
        background_charge_c: np.ndarray | None = None,
    ) -> np.ndarray:
        """Solve initial vacuum Poisson ``A_vac phi^0 = Q^0`` and seed continuity charge tracking."""

        q_total = np.zeros(self.masks.grid.node_shape, dtype=np.float64)
        for species, particles in species_particles:
            if particles.count > 0:
                q_total += deposit_node_charge(self.masks, species, particles, fixed_point=False)
        if background_charge_c is not None:
            bg = np.asarray(background_charge_c, dtype=np.float64)
            if bg.shape != q_total.shape or not np.isfinite(bg).all():
                raise PIC2DValidationError("background_charge_c has wrong shape or is nonfinite")
            q_total += bg
        phi0 = self._poisson.solve(q_total, self.potentials).phi_v
        self.tracked_charge_c = q_total.copy()
        return phi0

    def _prepare_species(
        self,
        species_particles: Sequence[tuple[Species2D, ParticleArrays]],
        dt_s: float,
    ) -> tuple[list[_PreparedSpecies], np.ndarray]:
        """Compute per-particle stencils, Boris rotation matrices, ``v_hat``, and predictor current ``G^T J_hat``."""

        grid = self.masks.grid
        theta = self.config.theta
        j_hat_div = np.zeros(grid.node_shape, dtype=np.float64)
        prepared: list[_PreparedSpecies] = []

        for species, particles in species_particles:
            if particles.count == 0:
                continue
            i, j, s, t, gr00, gr10, gr01, gr11, gz00, gz10, gz01, gz11 = gradient_stencils(
                grid, particles.r_m, particles.z_m
            )
            br = gather_nodes(grid, self.b_r_t, particles.r_m, particles.z_m)
            bz = gather_nodes(grid, self.b_z_t, particles.r_m, particles.z_m)
            a_rr, a_rt, a_rz, a_tr, a_tt, a_tz, a_zt, a_zz = boris_rotation_components(
                br, bz, species.charge_c, species.mass_kg, dt_s
            )
            vr = particles.vr_m_per_s
            vt = particles.vt_m_per_s
            vz = particles.vz_m_per_s
            vhat_r = a_rr * vr + a_rt * vt + a_rz * vz
            vhat_t = a_tr * vr + a_tt * vt + a_tz * vz
            vhat_z = a_rz * vr + a_zt * vt + a_zz * vz

            qw = species.charge_c * species.macro_weight
            jr = qw * vhat_r
            jz = qw * vhat_z
            np.add.at(j_hat_div, (i, j), gr00 * jr + gz00 * jz)
            np.add.at(j_hat_div, (i + 1, j), gr10 * jr + gz10 * jz)
            np.add.at(j_hat_div, (i, j + 1), gr01 * jr + gz01 * jz)
            np.add.at(j_hat_div, (i + 1, j + 1), gr11 * jr + gz11 * jz)

            mass_coeff = (0.5 * theta * dt_s * dt_s) * (species.charge_c**2 * species.macro_weight / species.mass_kg)
            half_kick = species.charge_c * dt_s / (2.0 * species.mass_kg)
            prepared.append(
                _PreparedSpecies(
                    species=species,
                    particles=particles,
                    i=i,
                    j=j,
                    s=s,
                    t=t,
                    gr00=gr00,
                    gr10=gr10,
                    gr01=gr01,
                    gr11=gr11,
                    gz00=gz00,
                    gz10=gz10,
                    gz01=gz01,
                    gz11=gz11,
                    alpha_rr=a_rr,
                    alpha_rt=a_rt,
                    alpha_rz=a_rz,
                    alpha_tr=a_tr,
                    alpha_tt=a_tt,
                    alpha_tz=a_tz,
                    alpha_zt=a_zt,
                    alpha_zz=a_zz,
                    vhat_r=vhat_r,
                    vhat_t=vhat_t,
                    vhat_z=vhat_z,
                    mass_coeff=mass_coeff,
                    half_kick=half_kick,
                    qw=qw,
                )
            )
        return prepared, j_hat_div

    def mass_matvec(self, phi: np.ndarray, prepared: Sequence[_PreparedSpecies]) -> np.ndarray:
        """Exact matrix-free particle mass-matrix operator ``M_imp @ phi``."""

        out = np.zeros_like(phi, dtype=np.float64)
        for sp in prepared:
            i, j = sp.i, sp.j
            p00 = phi[i, j]
            p10 = phi[i + 1, j]
            p01 = phi[i, j + 1]
            p11 = phi[i + 1, j + 1]
            gr_phi = sp.gr00 * p00 + sp.gr10 * p10 + sp.gr01 * p01 + sp.gr11 * p11
            gz_phi = sp.gz00 * p00 + sp.gz10 * p10 + sp.gz01 * p01 + sp.gz11 * p11
            wr = sp.mass_coeff * (sp.alpha_rr * gr_phi + sp.alpha_rz * gz_phi)
            wz = sp.mass_coeff * (sp.alpha_rz * gr_phi + sp.alpha_zz * gz_phi)
            np.add.at(out, (i, j), sp.gr00 * wr + sp.gz00 * wz)
            np.add.at(out, (i + 1, j), sp.gr10 * wr + sp.gz10 * wz)
            np.add.at(out, (i, j + 1), sp.gr01 * wr + sp.gz01 * wz)
            np.add.at(out, (i + 1, j + 1), sp.gr11 * wr + sp.gz11 * wz)
        return out

    def assemble_mass_diagonal(self, prepared: Sequence[_PreparedSpecies]) -> np.ndarray:
        """Exact nodal diagonal of ``M_imp`` for Jacobi preconditioning."""

        diag = np.zeros(self.masks.grid.node_shape, dtype=np.float64)
        for sp in prepared:
            i, j = sp.i, sp.j
            c = sp.mass_coeff
            arr, arz, azz = sp.alpha_rr, sp.alpha_rz, sp.alpha_zz
            for di, dj, gr, gz in (
                (0, 0, sp.gr00, sp.gz00),
                (1, 0, sp.gr10, sp.gz10),
                (0, 1, sp.gr01, sp.gz01),
                (1, 1, sp.gr11, sp.gz11),
            ):
                val = c * (gr * gr * arr + 2.0 * gr * gz * arz + gz * gz * azz)
                np.add.at(diag, (i + di, j + dj), val)
        return diag

    def assemble_effective_conductances(
        self, prepared: Sequence[_PreparedSpecies]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Lumped non-negative SPD edge conductances ``(cond_r_eff, cond_z_eff)`` spectrally equivalent to ``A_vac + M_imp``."""

        cond_r = self.masks.cond_r.copy()
        cond_z = self.masks.cond_z.copy()
        inv_dr2 = 1.0 / (self.masks.grid.dr_m**2)
        inv_dz2 = 1.0 / (self.masks.grid.dz_m**2)
        for sp in prepared:
            i, j, s, t = sp.i, sp.j, sp.s, sp.t
            wr = sp.mass_coeff * sp.alpha_rr * inv_dr2
            wz = sp.mass_coeff * sp.alpha_zz * inv_dz2
            np.add.at(cond_r, (i, j), wr * (1.0 - t))
            np.add.at(cond_r, (i, j + 1), wr * t)
            np.add.at(cond_z, (i, j), wz * (1.0 - s))
            np.add.at(cond_z, (i + 1, j), wz * s)
        return cond_r, cond_z

    def _solve_field_system(
        self,
        rhs: np.ndarray,
        initial_x: np.ndarray,
        prepared: Sequence[_PreparedSpecies],
        cond_r_eff: np.ndarray,
        cond_z_eff: np.ndarray,
    ) -> tuple[np.ndarray, int, float, float, float]:
        """Solve ``(A_vac + M_imp)_uu x = rhs_u`` via FP64 Flexible PCG."""

        unknown = self.unknown
        use_exact = self.config.use_mass_matrix

        def matvec(v: np.ndarray) -> np.ndarray:
            if use_exact:
                out = apply_operator(self.masks, v) + self.mass_matvec(v, prepared)
            else:
                out = apply_operator_conductances(cond_r_eff, cond_z_eff, v)
            out[~unknown] = 0.0
            return out

        if self.mg_preconditioner is not None:
            self.mg_preconditioner.update_operator(cond_r_eff, cond_z_eff)
            precond = self.mg_preconditioner.precondition
        else:
            full_diag = self.masks.diagonal + (
                self.assemble_mass_diagonal(prepared) if use_exact else 0.0
            )
            if not use_exact:
                full_diag = np.zeros_like(self.masks.diagonal)
                full_diag[:-1, :] += cond_r_eff
                full_diag[1:, :] += cond_r_eff
                full_diag[:, :-1] += cond_z_eff
                full_diag[:, 1:] += cond_z_eff
            inv_diag = np.zeros_like(full_diag)
            inv_diag[unknown] = 1.0 / full_diag[unknown]
            precond = lambda r: inv_diag * r

        rhs_norm = float(np.linalg.norm(rhs))
        tolerance = max(self.config.absolute_tolerance, self.config.relative_tolerance * rhs_norm)
        x = np.where(unknown, initial_x, 0.0)
        residual = rhs - matvec(x)
        true_residual = float(np.linalg.norm(residual))
        iterations = 0
        restarts = 0
        window = self.config.fcg_window

        while true_residual > tolerance and iterations < self.config.max_iterations and restarts <= 4:
            p_hist: list[np.ndarray] = []
            q_hist: list[np.ndarray] = []
            d_hist: list[float] = []
            while iterations < self.config.max_iterations:
                iterations += 1
                z = precond(residual)
                p = z.copy()
                for p_prev, q_prev, d_prev in zip(p_hist, q_hist, d_hist):
                    beta = -float(np.vdot(z, q_prev)) / d_prev
                    p += beta * p_prev
                q = matvec(p)
                denom = float(np.vdot(p, q))
                if not isfinite(denom) or denom <= 0.0:
                    p = z
                    q = matvec(p)
                    denom = float(np.vdot(p, q))
                    if not isfinite(denom) or denom <= 0.0:
                        raise PIC2DConvergenceError("ExactECsim FCG lost positive definiteness")
                    p_hist.clear()
                    q_hist.clear()
                    d_hist.clear()
                alpha = float(np.vdot(p, residual)) / denom
                x += alpha * p
                residual -= alpha * q
                res_norm = float(np.linalg.norm(residual))
                if not isfinite(res_norm):
                    raise PIC2DConvergenceError("ExactECsim FCG residual became nonfinite")
                if res_norm <= tolerance:
                    break
                p_hist.append(p)
                q_hist.append(q)
                d_hist.append(denom)
                if len(p_hist) > window:
                    p_hist.pop(0)
                    q_hist.pop(0)
                    d_hist.pop(0)
            residual = rhs - matvec(x)
            true_residual = float(np.linalg.norm(residual))
            restarts += 1

        if not isfinite(true_residual) or true_residual > tolerance:
            raise PIC2DConvergenceError(
                f"ExactECsim linear solve failed to converge: true_residual={true_residual:.3e}, "
                f"tolerance={tolerance:.3e}, iterations={iterations}"
            )
        return x, iterations, true_residual, rhs_norm, tolerance

    def step(
        self,
        species_particles: Sequence[tuple[Species2D, ParticleArrays]],
        phi_v: np.ndarray,
        dt_s: float,
    ) -> tuple[np.ndarray, list[ParticleArrays], ExactECsimStepDiagnostics]:
        """Advance fields and particles by one exact energy-conserving ECsim step ``dt_s``."""

        if not isfinite(dt_s) or dt_s <= 0.0:
            raise PIC2DValidationError("dt_s must be finite and positive")
        phi_n = np.asarray(phi_v, dtype=np.float64)
        if phi_n.shape != self.masks.grid.node_shape or not np.isfinite(phi_n).all():
            raise PIC2DValidationError("phi_v has wrong shape or is nonfinite")

        theta = self.config.theta
        unknown = self.unknown

        # 1. Predict midpoint velocities and accumulate predictor current divergence
        prepared, j_hat_div = self._prepare_species(species_particles, dt_s)
        cond_r_eff, cond_z_eff = self.assemble_effective_conductances(prepared)

        # 2. Assemble unknown-block RHS for phi^{n+theta} = x + boundary
        #    (A_vac + M_imp)(x + boundary) = A_vac (phi_u^n + boundary) + theta * dt * j_hat_div
        #    => (A_vac + M_imp) x = A_vac phi_u^n + theta * dt * j_hat_div - M_imp boundary
        phi_u_n = np.where(unknown, phi_n, 0.0)
        rhs = apply_operator(self.masks, phi_u_n) + (theta * dt_s) * j_hat_div
        if np.any(self.boundary != 0.0):
            if self.config.use_mass_matrix:
                rhs -= self.mass_matvec(self.boundary, prepared)
            else:
                rhs -= apply_operator_conductances(cond_r_eff, cond_z_eff, self.boundary) - apply_operator(
                    self.masks, self.boundary
                )
        rhs[~unknown] = 0.0

        # 3. Solve strictly SPD system for phi_u^{n+theta}
        x_theta, iters, true_res, rhs_norm, tolerance = self._solve_field_system(
            rhs, phi_u_n, prepared, cond_r_eff, cond_z_eff
        )
        phi_theta = self.boundary.copy()
        phi_theta[unknown] = x_theta[unknown]
        phi_next = (1.0 / theta) * phi_theta - ((1.0 - theta) / theta) * phi_n
        phi_next[~unknown] = self.boundary[~unknown]

        # 4. Exact implicit-midpoint velocity push & cylindrical position advance
        delta_q_j = np.zeros(self.masks.grid.node_shape, dtype=np.float64)
        new_particles_by_idx: dict[int, ParticleArrays] = {}
        sp_map = {id(sp.particles): sp for sp in prepared}
        total_ke = 0.0
        total_absorbed = 0

        for idx, (species, particles) in enumerate(species_particles):
            if particles.count == 0:
                new_particles_by_idx[idx] = particles.copy()
                continue
            sp = sp_map[id(particles)]
            i, j = sp.i, sp.j
            p00 = phi_theta[i, j]
            p10 = phi_theta[i + 1, j]
            p01 = phi_theta[i, j + 1]
            p11 = phi_theta[i + 1, j + 1]
            er = -(sp.gr00 * p00 + sp.gr10 * p10 + sp.gr01 * p01 + sp.gr11 * p11)
            ez = -(sp.gz00 * p00 + sp.gz10 * p10 + sp.gz01 * p01 + sp.gz11 * p11)

            hk = sp.half_kick
            vbar_r = sp.vhat_r + hk * (sp.alpha_rr * er + sp.alpha_rz * ez)
            vbar_t = sp.vhat_t + hk * (sp.alpha_tr * er + sp.alpha_tz * ez)
            vbar_z = sp.vhat_z + hk * (sp.alpha_rz * er + sp.alpha_zz * ez)

            vr_next = 2.0 * vbar_r - particles.vr_m_per_s
            vt_next = 2.0 * vbar_t - particles.vt_m_per_s
            vz_next = 2.0 * vbar_z - particles.vz_m_per_s

            # Exact continuity charge deposit dt * sum_p q_p W_p G_p^T v_bar_{p,(r,z)}
            jr_bar = (dt_s * sp.qw) * vbar_r
            jz_bar = (dt_s * sp.qw) * vbar_z
            np.add.at(delta_q_j, (i, j), sp.gr00 * jr_bar + sp.gz00 * jz_bar)
            np.add.at(delta_q_j, (i + 1, j), sp.gr10 * jr_bar + sp.gz10 * jz_bar)
            np.add.at(delta_q_j, (i, j + 1), sp.gr01 * jr_bar + sp.gz01 * jz_bar)
            np.add.at(delta_q_j, (i + 1, j + 1), sp.gr11 * jr_bar + sp.gz11 * jz_bar)

            # Cylindrical meridional Cartesian position advance with midpoint velocity
            x_cart = particles.r_m + vbar_r * dt_s
            y_cart = vbar_t * dt_s
            r_new = np.hypot(x_cart, y_cart)
            with np.errstate(invalid="ignore", divide="ignore"):
                cos_a = np.where(r_new > 0.0, x_cart / r_new, 1.0)
                sin_a = np.where(r_new > 0.0, y_cart / r_new, 0.0)
            vr_rot = vr_next * cos_a + vt_next * sin_a
            vt_rot = -vr_next * sin_a + vt_next * cos_a
            z_new = particles.z_m + vbar_z * dt_s

            if self.config.boundary_mode == "reflect":
                r_new, z_new, vr_rot, vt_rot, vz_next = _reflect_cylindrical_positions(
                    self.masks, r_new, z_new, vr_rot, vt_rot, vz_next
                )
                updated = ParticleArrays(
                    r_new, z_new, vr_rot, vt_rot, vz_next,
                    None if particles.charge_state is None else particles.charge_state.copy(),
                )
            else:
                keep = _absorb_cylindrical_positions(self.masks, r_new, z_new)
                total_absorbed += int(np.count_nonzero(~keep))
                updated = ParticleArrays(
                    r_new[keep],
                    z_new[keep],
                    vr_rot[keep],
                    vt_rot[keep],
                    vz_next[keep],
                    None if particles.charge_state is None else particles.charge_state[keep].copy(),
                )
            new_particles_by_idx[idx] = updated
            total_ke += nonrelativistic_kinetic_energy_j(species, updated)

        new_particles = [new_particles_by_idx[k] for k in range(len(species_particles))]

        # 5. Exact continuity, Gauss law and energy diagnostics
        a_delta_phi = apply_operator(self.masks, phi_next - phi_n)
        cont_res = a_delta_phi - delta_q_j
        cont_res[~unknown] = 0.0
        continuity_residual_l2 = float(np.linalg.norm(cont_res))
        charge_conservation_error_c = abs(float(np.sum(delta_q_j)))

        if self.tracked_charge_c is None:
            self.tracked_charge_c = apply_operator(self.masks, phi_n)
        self.tracked_charge_c = self.tracked_charge_c + delta_q_j
        gauss_diff = apply_operator(self.masks, phi_next) - self.tracked_charge_c
        gauss_diff[~unknown] = 0.0
        gauss_residual_l2 = float(np.linalg.norm(gauss_diff))

        e_field = field_energy_j(self.masks, phi_next)
        diagnostics = ExactECsimStepDiagnostics(
            converged=True,
            iterations=iters,
            true_residual_l2=true_res,
            rhs_l2=rhs_norm,
            tolerance=tolerance,
            kinetic_energy_j=total_ke,
            field_energy_j=e_field,
            total_energy_j=total_ke + e_field,
            continuity_residual_l2=continuity_residual_l2,
            gauss_residual_l2=gauss_residual_l2,
            charge_conservation_error_c=charge_conservation_error_c,
            absorbed_count=total_absorbed,
        )
        return phi_next, new_particles, diagnostics


# --------------------------------------------------------------------------- CUDA / Warp Kernels

if wp is not None:
    F64 = wp.float64

    @wp.kernel
    def ecsim_exact_predict_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64),
        vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        n_particles: int,
        b_r: wp.array(dtype=F64),
        b_z: wp.array(dtype=F64),
        dr: F64,
        dz: F64,
        z_min: F64,
        nr: int,
        nz: int,
        charge: F64,
        mass: F64,
        weight: F64,
        dt: F64,
        theta: F64,
        vhat_r: wp.array(dtype=F64),
        vhat_t: wp.array(dtype=F64),
        vhat_z: wp.array(dtype=F64),
        alpha_rr: wp.array(dtype=F64),
        alpha_rz: wp.array(dtype=F64),
        alpha_zz: wp.array(dtype=F64),
        alpha_tr: wp.array(dtype=F64),
        alpha_tz: wp.array(dtype=F64),
        rhs_j: wp.array(dtype=F64),
    ):
        """Form Boris midpoint tensor ``alpha_p``, predictor ``v_hat = alpha_p v^n``, and deposit ``theta dt G^T J_hat``."""

        p = wp.tid()
        if p >= n_particles or alive[p] == 0:
            return
        fr = r[p] / dr
        fz = (z[p] - z_min) / dz
        i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
        j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        s = fr - F64(i)
        t = fz - F64(j)
        stride = nz + 1
        n00 = i * stride + j
        n10 = n00 + stride
        n01 = n00 + 1
        n11 = n10 + 1

        w00 = (F64(1.0) - s) * (F64(1.0) - t)
        w10 = s * (F64(1.0) - t)
        w01 = (F64(1.0) - s) * t
        w11 = s * t
        br = w00 * b_r[n00] + w10 * b_r[n10] + w01 * b_r[n01] + w11 * b_r[n11]
        bz = w00 * b_z[n00] + w10 * b_z[n10] + w01 * b_z[n01] + w11 * b_z[n11]

        hk = charge * dt / (F64(2.0) * mass)
        beta_r = hk * br
        beta_z = hk * bz
        inv_d = F64(1.0) / (F64(1.0) + beta_r * beta_r + beta_z * beta_z)

        arr = (F64(1.0) + beta_r * beta_r) * inv_d
        arz = (beta_r * beta_z) * inv_d
        azz = (F64(1.0) + beta_z * beta_z) * inv_d
        art = beta_z * inv_d
        atr = -art
        att = inv_d
        atz = beta_r * inv_d
        azt = -atz

        vr0 = vr[p]
        vt0 = vt[p]
        vz0 = vz[p]
        vhr = arr * vr0 + art * vt0 + arz * vz0
        vht = atr * vr0 + att * vt0 + atz * vz0
        vhz = arz * vr0 + azt * vt0 + azz * vz0

        vhat_r[p] = vhr
        vhat_t[p] = vht
        vhat_z[p] = vhz
        alpha_rr[p] = arr
        alpha_rz[p] = arz
        alpha_zz[p] = azz
        alpha_tr[p] = atr
        alpha_tz[p] = atz

        inv_dr = F64(1.0) / dr
        inv_dz = F64(1.0) / dz
        gr00 = -(F64(1.0) - t) * inv_dr
        gr10 = (F64(1.0) - t) * inv_dr
        gr01 = -t * inv_dr
        gr11 = t * inv_dr
        gz00 = -(F64(1.0) - s) * inv_dz
        gz10 = -s * inv_dz
        gz01 = (F64(1.0) - s) * inv_dz
        gz11 = s * inv_dz

        scale = theta * dt * charge * weight
        jr = scale * vhr
        jz = scale * vhz
        wp.atomic_add(rhs_j, n00, gr00 * jr + gz00 * jz)
        wp.atomic_add(rhs_j, n10, gr10 * jr + gz10 * jz)
        wp.atomic_add(rhs_j, n01, gr01 * jr + gz01 * jz)
        wp.atomic_add(rhs_j, n11, gr11 * jr + gz11 * jz)

    @wp.kernel
    def ecsim_exact_mass_diag_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        n_particles: int,
        alpha_rr: wp.array(dtype=F64),
        alpha_rz: wp.array(dtype=F64),
        alpha_zz: wp.array(dtype=F64),
        dr: F64,
        dz: F64,
        z_min: F64,
        nr: int,
        nz: int,
        mass_coeff: F64,
        mass_diag: wp.array(dtype=F64),
        cond_r_eff: wp.array(dtype=F64),
        cond_z_eff: wp.array(dtype=F64),
    ):
        """Accumulate exact ``M_imp`` nodal diagonal and lumped SPD edge conductances for MG preconditioning."""

        p = wp.tid()
        if p >= n_particles or alive[p] == 0:
            return
        fr = r[p] / dr
        fz = (z[p] - z_min) / dz
        i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
        j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        s = fr - F64(i)
        t = fz - F64(j)
        stride = nz + 1
        n00 = i * stride + j
        n10 = n00 + stride
        n01 = n00 + 1
        n11 = n10 + 1

        inv_dr = F64(1.0) / dr
        inv_dz = F64(1.0) / dz
        gr00 = -(F64(1.0) - t) * inv_dr
        gr10 = (F64(1.0) - t) * inv_dr
        gr01 = -t * inv_dr
        gr11 = t * inv_dr
        gz00 = -(F64(1.0) - s) * inv_dz
        gz10 = -s * inv_dz
        gz01 = (F64(1.0) - s) * inv_dz
        gz11 = s * inv_dz

        arr = alpha_rr[p]
        arz = alpha_rz[p]
        azz = alpha_zz[p]
        d00 = mass_coeff * (gr00 * gr00 * arr + F64(2.0) * gr00 * gz00 * arz + gz00 * gz00 * azz)
        d10 = mass_coeff * (gr10 * gr10 * arr + F64(2.0) * gr10 * gz10 * arz + gz10 * gz10 * azz)
        d01 = mass_coeff * (gr01 * gr01 * arr + F64(2.0) * gr01 * gz01 * arz + gz01 * gz01 * azz)
        d11 = mass_coeff * (gr11 * gr11 * arr + F64(2.0) * gr11 * gz11 * arz + gz11 * gz11 * azz)
        wp.atomic_add(mass_diag, n00, d00)
        wp.atomic_add(mass_diag, n10, d10)
        wp.atomic_add(mass_diag, n01, d01)
        wp.atomic_add(mass_diag, n11, d11)

        # Lumped SPD edge conductances for WarpECsimMG preconditioning
        wr = mass_coeff * arr * inv_dr * inv_dr
        wz = mass_coeff * azz * inv_dz * inv_dz
        er_idx = i * stride + j
        wp.atomic_add(cond_r_eff, er_idx, wr * (F64(1.0) - t))
        wp.atomic_add(cond_r_eff, er_idx + 1, wr * t)
        ez_idx = i * nz + j
        wp.atomic_add(cond_z_eff, ez_idx, wz * (F64(1.0) - s))
        wp.atomic_add(cond_z_eff, ez_idx + nz, wz * s)

    @wp.kernel
    def ecsim_exact_matvec_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        n_particles: int,
        alpha_rr: wp.array(dtype=F64),
        alpha_rz: wp.array(dtype=F64),
        alpha_zz: wp.array(dtype=F64),
        dr: F64,
        dz: F64,
        z_min: F64,
        nr: int,
        nz: int,
        mass_coeff: F64,
        x: wp.array(dtype=F64),
        y: wp.array(dtype=F64),
    ):
        """Matrix-free exact particle mass-matrix operator: ``y += M_imp @ x``."""

        p = wp.tid()
        if p >= n_particles or alive[p] == 0:
            return
        fr = r[p] / dr
        fz = (z[p] - z_min) / dz
        i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
        j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        s = fr - F64(i)
        t = fz - F64(j)
        stride = nz + 1
        n00 = i * stride + j
        n10 = n00 + stride
        n01 = n00 + 1
        n11 = n10 + 1

        inv_dr = F64(1.0) / dr
        inv_dz = F64(1.0) / dz
        gr00 = -(F64(1.0) - t) * inv_dr
        gr10 = (F64(1.0) - t) * inv_dr
        gr01 = -t * inv_dr
        gr11 = t * inv_dr
        gz00 = -(F64(1.0) - s) * inv_dz
        gz10 = -s * inv_dz
        gz01 = (F64(1.0) - s) * inv_dz
        gz11 = s * inv_dz

        p00 = x[n00]
        p10 = x[n10]
        p01 = x[n01]
        p11 = x[n11]
        gr_x = gr00 * p00 + gr10 * p10 + gr01 * p01 + gr11 * p11
        gz_x = gz00 * p00 + gz10 * p10 + gz01 * p01 + gz11 * p11

        arr = alpha_rr[p]
        arz = alpha_rz[p]
        azz = alpha_zz[p]
        wr = mass_coeff * (arr * gr_x + arz * gz_x)
        wz = mass_coeff * (arz * gr_x + azz * gz_x)

        wp.atomic_add(y, n00, gr00 * wr + gz00 * wz)
        wp.atomic_add(y, n10, gr10 * wr + gz10 * wz)
        wp.atomic_add(y, n01, gr01 * wr + gz01 * wz)
        wp.atomic_add(y, n11, gr11 * wr + gz11 * wz)

    @wp.kernel
    def ecsim_exact_push_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64),
        vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        n_particles: int,
        vhat_r: wp.array(dtype=F64),
        vhat_t: wp.array(dtype=F64),
        vhat_z: wp.array(dtype=F64),
        alpha_rr: wp.array(dtype=F64),
        alpha_rz: wp.array(dtype=F64),
        alpha_zz: wp.array(dtype=F64),
        alpha_tr: wp.array(dtype=F64),
        alpha_tz: wp.array(dtype=F64),
        phi_theta: wp.array(dtype=F64),
        top_plasma_cell: wp.array(dtype=wp.int32),
        plasma_cell: wp.array(dtype=wp.int32),
        dr: F64,
        dz: F64,
        z_min: F64,
        z_max: F64,
        nr: int,
        nz: int,
        half_kick: F64,
        dt: F64,
        qw: F64,
        reflect_mode: int,
        delta_q_j: wp.array(dtype=F64),
    ):
        """Exact implicit-midpoint velocity push ``v^{n+1} = 2 v_bar - v^n``, continuity deposit, and cylindrical advance."""

        p = wp.tid()
        if p >= n_particles or alive[p] == 0:
            return
        rp = r[p]
        zp = z[p]
        fr = rp / dr
        fz = (zp - z_min) / dz
        i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
        j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        s = fr - F64(i)
        t = fz - F64(j)
        stride = nz + 1
        n00 = i * stride + j
        n10 = n00 + stride
        n01 = n00 + 1
        n11 = n10 + 1

        inv_dr = F64(1.0) / dr
        inv_dz = F64(1.0) / dz
        gr00 = -(F64(1.0) - t) * inv_dr
        gr10 = (F64(1.0) - t) * inv_dr
        gr01 = -t * inv_dr
        gr11 = t * inv_dr
        gz00 = -(F64(1.0) - s) * inv_dz
        gz10 = -s * inv_dz
        gz01 = (F64(1.0) - s) * inv_dz
        gz11 = s * inv_dz

        p00 = phi_theta[n00]
        p10 = phi_theta[n10]
        p01 = phi_theta[n01]
        p11 = phi_theta[n11]
        er = -(gr00 * p00 + gr10 * p10 + gr01 * p01 + gr11 * p11)
        ez = -(gz00 * p00 + gz10 * p10 + gz01 * p01 + gz11 * p11)

        arr = alpha_rr[p]
        arz = alpha_rz[p]
        azz = alpha_zz[p]
        atr = alpha_tr[p]
        atz = alpha_tz[p]

        vbar_r = vhat_r[p] + half_kick * (arr * er + arz * ez)
        vbar_t = vhat_t[p] + half_kick * (atr * er + atz * ez)
        vbar_z = vhat_z[p] + half_kick * (arz * er + azz * ez)

        vr_next = F64(2.0) * vbar_r - vr[p]
        vt_next = F64(2.0) * vbar_t - vt[p]
        vz_next = F64(2.0) * vbar_z - vz[p]

        jr = dt * qw * vbar_r
        jz = dt * qw * vbar_z
        wp.atomic_add(delta_q_j, n00, gr00 * jr + gz00 * jz)
        wp.atomic_add(delta_q_j, n10, gr10 * jr + gz10 * jz)
        wp.atomic_add(delta_q_j, n01, gr01 * jr + gz01 * jz)
        wp.atomic_add(delta_q_j, n11, gr11 * jr + gz11 * jz)

        x_cart = rp + vbar_r * dt
        y_cart = vbar_t * dt
        r_new = wp.sqrt(x_cart * x_cart + y_cart * y_cart)
        cos_a = F64(1.0)
        sin_a = F64(0.0)
        if r_new > F64(0.0):
            cos_a = x_cart / r_new
            sin_a = y_cart / r_new
        vr_rot = vr_next * cos_a + vt_next * sin_a
        vt_rot = -vr_next * sin_a + vt_next * cos_a
        z_new = zp + vbar_z * dt

        if reflect_mode != 0:
            eps_r = F64(1.0e-12) * dr
            eps_z = F64(1.0e-12) * dz
            for _ in range(8):
                if z_new < z_min:
                    z_new = F64(2.0) * z_min - z_new
                    vz_next = -vz_next
                elif z_new > z_max:
                    z_new = F64(2.0) * z_max - z_new
                    vz_next = -vz_next
                else:
                    break
            z_new = wp.clamp(z_new, z_min + eps_z, z_max - eps_z)
            for _ in range(8):
                jc = wp.clamp(int(wp.floor((z_new - z_min) / dz)), 0, nz - 1)
                r_wall = F64(top_plasma_cell[jc] + 1) * dr
                if r_new > r_wall:
                    r_new = F64(2.0) * r_wall - r_new
                    vr_rot = -vr_rot
                elif r_new < F64(0.0):
                    r_new = -r_new
                    vr_rot = -vr_rot
                else:
                    break
            jc = wp.clamp(int(wp.floor((z_new - z_min) / dz)), 0, nz - 1)
            r_wall = F64(top_plasma_cell[jc] + 1) * dr
            r_new = wp.clamp(r_new, F64(0.0), r_wall - eps_r)
            r[p] = r_new
            z[p] = z_new
            vr[p] = vr_rot
            vt[p] = vt_rot
            vz[p] = vz_next
        else:
            keep = 1
            if z_new < z_min or z_new >= z_max or r_new < F64(0.0):
                keep = 0
            else:
                fi = int(wp.floor(r_new / dr))
                fj = wp.clamp(int(wp.floor((z_new - z_min) / dz)), 0, nz - 1)
                if fi < 0 or fi >= nr or plasma_cell[fi * nz + fj] == 0:
                    keep = 0
            if keep != 0:
                r[p] = r_new
                z[p] = z_new
                vr[p] = vr_rot
                vt[p] = vt_rot
                vz[p] = vz_next
            else:
                alive[p] = 0

    @wp.kernel
    def ecsim_exact_mask_kernel(vec: wp.array(dtype=F64), unknown: wp.array(dtype=wp.int32)):
        n = wp.tid()
        if unknown[n] == 0:
            vec[n] = F64(0.0)

    @wp.kernel
    def ecsim_exact_add_masked_kernel(
        a: wp.array(dtype=F64),
        b: wp.array(dtype=F64),
        unknown: wp.array(dtype=wp.int32),
        out: wp.array(dtype=F64),
    ):
        n = wp.tid()
        if unknown[n] == 0:
            out[n] = F64(0.0)
        else:
            out[n] = a[n] + b[n]

    @wp.kernel
    def ecsim_exact_sub_masked_kernel(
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
    def ecsim_exact_axpy_kernel(y: wp.array(dtype=F64), alpha: F64, x: wp.array(dtype=F64)):
        n = wp.tid()
        y[n] = y[n] + alpha * x[n]

    @wp.kernel
    def ecsim_exact_update_phi_kernel(
        phi_theta: wp.array(dtype=F64),
        phi_n: wp.array(dtype=F64),
        boundary: wp.array(dtype=F64),
        unknown: wp.array(dtype=wp.int32),
        inv_theta: F64,
        om_over_theta: F64,
        phi_next: wp.array(dtype=F64),
    ):
        n = wp.tid()
        if unknown[n] == 0:
            phi_next[n] = boundary[n]
        else:
            phi_next[n] = inv_theta * phi_theta[n] - om_over_theta * phi_n[n]

    @wp.kernel
    def ecsim_exact_jacobi_apply_kernel(
        r: wp.array(dtype=F64),
        vac_diag: wp.array(dtype=F64),
        mass_diag: wp.array(dtype=F64),
        unknown: wp.array(dtype=wp.int32),
        z: wp.array(dtype=F64),
    ):
        n = wp.tid()
        if unknown[n] == 0:
            z[n] = F64(0.0)
        else:
            z[n] = r[n] / (vac_diag[n] + mass_diag[n])


class WarpExactECsimSolver2D:
    """Warp (CUDA or CPU) exact energy-conserving ECsim solver using the four Warp ECsim kernels.

    Pairs ``ecsim_exact_predict_kernel``, ``ecsim_exact_mass_diag_kernel``,
    ``ecsim_exact_matvec_kernel``, and ``ecsim_exact_push_kernel`` with
    ``WarpECsimMG`` FP32-MG preconditioning inside FP64 Flexible PCG.
    """

    def __init__(
        self,
        masks: MeshMasks,
        device: Any,
        potentials: BoundaryPotentials = _DEFAULT_POTENTIALS,
        config: ExactECsimConfig = _DEFAULT_ECSIM_CONFIG,
        *,
        b_r_t: np.ndarray | None = None,
        b_z_t: np.ndarray | None = None,
        mg_config: ECsimMGConfig | None = None,
    ) -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is unavailable")
        self.masks = masks
        self.device = device
        self.potentials = potentials
        self.config = config
        self.nr, self.nz = masks.grid.cell_shape
        self.node_count = int(np.prod(masks.grid.node_shape))
        self.unknown_mask = masks.unknown_node

        shape = masks.grid.node_shape
        br = np.zeros(shape, dtype=np.float64) if b_r_t is None else np.ascontiguousarray(b_r_t, dtype=np.float64)
        bz = np.zeros(shape, dtype=np.float64) if b_z_t is None else np.ascontiguousarray(b_z_t, dtype=np.float64)
        boundary = boundary_potential_array(masks, potentials)

        f64 = lambda a: wp.array(np.ascontiguousarray(a, dtype=np.float64).ravel(), dtype=wp.float64, device=device)
        i32 = lambda a: wp.array(np.ascontiguousarray(a, dtype=np.int32).ravel(), dtype=wp.int32, device=device)
        zeros = lambda: wp.zeros(self.node_count, dtype=wp.float64, device=device)

        self.d_unknown = i32(masks.unknown_node)
        self.d_top_plasma = i32(masks.top_plasma_cell)
        self.d_plasma_cell = i32(masks.plasma_cell)
        self.d_cond_r_vac = f64(masks.cond_r)
        self.d_cond_z_vac = f64(masks.cond_z)
        self.d_vac_diag = f64(masks.diagonal)
        self.d_cond_r_eff = wp.zeros(masks.cond_r.size, dtype=wp.float64, device=device)
        self.d_cond_z_eff = wp.zeros(masks.cond_z.size, dtype=wp.float64, device=device)
        self.d_boundary = f64(boundary)
        self.d_br = f64(br)
        self.d_bz = f64(bz)

        self.d_phi_n = zeros()
        self.d_phi_u_n = zeros()
        self.d_phi_theta = zeros()
        self.d_phi_next = zeros()
        self.d_rhs = zeros()
        self.d_rhs_j = zeros()
        self.d_mass_diag = zeros()
        self.d_delta_q_j = zeros()
        self.d_x = zeros()
        self.d_r = zeros()
        self.d_z = zeros()
        self.d_ax = zeros()
        self.d_mb = zeros()

        self.threads = int(min(REDUCTION_THREADS, max(64, self.node_count)))
        self.groups = (self.threads + REDUCTION_GROUP - 1) // REDUCTION_GROUP
        self.partial = wp.zeros(self.threads, dtype=wp.float64, device=device)
        self.stage = wp.zeros(self.groups, dtype=wp.float64, device=device)
        self.scalar = wp.zeros(1, dtype=wp.float64, device=device)

        self._ring = config.fcg_window + 1
        self._p_bufs = [zeros() for _ in range(self._ring)]
        self._q_bufs = [zeros() for _ in range(self._ring)]

        self.mg: WarpECsimMG | None = None
        if config.use_multigrid_preconditioner:
            self.mg = WarpECsimMG(masks, device, mg_config or ECsimMGConfig())
        self.tracked_charge_c: np.ndarray | None = None
        self._has_nonzero_boundary = bool(np.any(boundary != 0.0))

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

    def step(
        self,
        species_particles: Sequence[tuple[Species2D, ParticleArrays]],
        phi_v: np.ndarray,
        dt_s: float,
    ) -> tuple[np.ndarray, list[ParticleArrays], ExactECsimStepDiagnostics]:
        """Run one exact ECsim step on the Warp device (CPU or CUDA)."""

        if not isfinite(dt_s) or dt_s <= 0.0:
            raise PIC2DValidationError("dt_s must be finite and positive")
        phi_n = np.asarray(phi_v, dtype=np.float64)
        grid = self.masks.grid
        theta = self.config.theta
        dev = self.device

        wp.copy(self.d_phi_n, wp.array(np.ascontiguousarray(phi_n.ravel(), dtype=np.float64), dtype=wp.float64, device=dev))
        phi_u_n = np.where(self.unknown_mask, phi_n, 0.0)
        wp.copy(self.d_phi_u_n, wp.array(np.ascontiguousarray(phi_u_n.ravel(), dtype=np.float64), dtype=wp.float64, device=dev))

        self.d_rhs_j.zero_()
        self.d_mass_diag.zero_()
        wp.copy(self.d_cond_r_eff, self.d_cond_r_vac)
        wp.copy(self.d_cond_z_eff, self.d_cond_z_vac)

        dev_species: list[dict[str, Any]] = []
        for species, particles in species_particles:
            n_p = particles.count
            if n_p == 0:
                dev_species.append({"count": 0, "species": species, "particles": particles})
                continue
            d_r = wp.array(np.ascontiguousarray(particles.r_m, dtype=np.float64), dtype=wp.float64, device=dev)
            d_z = wp.array(np.ascontiguousarray(particles.z_m, dtype=np.float64), dtype=wp.float64, device=dev)
            d_vr = wp.array(np.ascontiguousarray(particles.vr_m_per_s, dtype=np.float64), dtype=wp.float64, device=dev)
            d_vt = wp.array(np.ascontiguousarray(particles.vt_m_per_s, dtype=np.float64), dtype=wp.float64, device=dev)
            d_vz = wp.array(np.ascontiguousarray(particles.vz_m_per_s, dtype=np.float64), dtype=wp.float64, device=dev)
            d_alive = wp.array(np.ones(n_p, dtype=np.int32), dtype=wp.int32, device=dev)
            d_vhr = wp.zeros(n_p, dtype=wp.float64, device=dev)
            d_vht = wp.zeros(n_p, dtype=wp.float64, device=dev)
            d_vhz = wp.zeros(n_p, dtype=wp.float64, device=dev)
            d_arr = wp.zeros(n_p, dtype=wp.float64, device=dev)
            d_arz = wp.zeros(n_p, dtype=wp.float64, device=dev)
            d_azz = wp.zeros(n_p, dtype=wp.float64, device=dev)
            d_atr = wp.zeros(n_p, dtype=wp.float64, device=dev)
            d_atz = wp.zeros(n_p, dtype=wp.float64, device=dev)
            mass_coeff = (0.5 * theta * dt_s * dt_s) * (species.charge_c**2 * species.macro_weight / species.mass_kg)
            half_kick = species.charge_c * dt_s / (2.0 * species.mass_kg)

            wp.launch(
                ecsim_exact_predict_kernel,
                dim=n_p,
                inputs=[
                    d_r, d_z, d_vr, d_vt, d_vz, d_alive, n_p,
                    self.d_br, self.d_bz,
                    grid.dr_m, grid.dz_m, grid.geometry.z_min_m, self.nr, self.nz,
                    species.charge_c, species.mass_kg, species.macro_weight, dt_s, theta,
                    d_vhr, d_vht, d_vhz, d_arr, d_arz, d_azz, d_atr, d_atz,
                    self.d_rhs_j,
                ],
                device=dev,
            )
            wp.launch(
                ecsim_exact_mass_diag_kernel,
                dim=n_p,
                inputs=[
                    d_r, d_z, d_alive, n_p,
                    d_arr, d_arz, d_azz,
                    grid.dr_m, grid.dz_m, grid.geometry.z_min_m, self.nr, self.nz,
                    mass_coeff, self.d_mass_diag, self.d_cond_r_eff, self.d_cond_z_eff,
                ],
                device=dev,
            )
            dev_species.append({
                "count": n_p,
                "species": species,
                "particles": particles,
                "r": d_r, "z": d_z, "vr": d_vr, "vt": d_vt, "vz": d_vz, "alive": d_alive,
                "vhr": d_vhr, "vht": d_vht, "vhz": d_vhz,
                "arr": d_arr, "arz": d_arz, "azz": d_azz, "atr": d_atr, "atz": d_atz,
                "mass_coeff": mass_coeff, "half_kick": half_kick,
                "qw": species.charge_c * species.macro_weight,
            })

        def full_matvec(x_dev: Any, out_dev: Any) -> None:
            if self.config.use_mass_matrix:
                wp.launch(
                    matvec_kernel,
                    dim=self.node_count,
                    inputs=[x_dev, self.d_unknown, self.d_cond_r_vac, self.d_cond_z_vac, self.nr, self.nz, out_dev],
                    device=dev,
                )
                for sp in dev_species:
                    if sp["count"] == 0:
                        continue
                    wp.launch(
                        ecsim_exact_matvec_kernel,
                        dim=sp["count"],
                        inputs=[
                            sp["r"], sp["z"], sp["alive"], sp["count"],
                            sp["arr"], sp["arz"], sp["azz"],
                            grid.dr_m, grid.dz_m, grid.geometry.z_min_m, self.nr, self.nz,
                            sp["mass_coeff"], x_dev, out_dev,
                        ],
                        device=dev,
                    )
                wp.launch(ecsim_exact_mask_kernel, dim=self.node_count, inputs=[out_dev, self.d_unknown], device=dev)
            else:
                wp.launch(
                    matvec_kernel,
                    dim=self.node_count,
                    inputs=[x_dev, self.d_unknown, self.d_cond_r_eff, self.d_cond_z_eff, self.nr, self.nz, out_dev],
                    device=dev,
                )

        # Assemble RHS = A_vac phi_u^n + rhs_j - M_imp boundary
        wp.launch(
            matvec_kernel,
            dim=self.node_count,
            inputs=[self.d_phi_u_n, self.d_unknown, self.d_cond_r_vac, self.d_cond_z_vac, self.nr, self.nz, self.d_ax],
            device=dev,
        )
        wp.launch(
            ecsim_exact_add_masked_kernel,
            dim=self.node_count,
            inputs=[self.d_ax, self.d_rhs_j, self.d_unknown, self.d_rhs],
            device=dev,
        )
        if self._has_nonzero_boundary:
            if self.config.use_mass_matrix:
                self.d_mb.zero_()
                for sp in dev_species:
                    if sp["count"] == 0:
                        continue
                    wp.launch(
                        ecsim_exact_matvec_kernel,
                        dim=sp["count"],
                        inputs=[
                            sp["r"], sp["z"], sp["alive"], sp["count"],
                            sp["arr"], sp["arz"], sp["azz"],
                            grid.dr_m, grid.dz_m, grid.geometry.z_min_m, self.nr, self.nz,
                            sp["mass_coeff"], self.d_boundary, self.d_mb,
                        ],
                        device=dev,
                    )
                wp.launch(
                    ecsim_exact_sub_masked_kernel,
                    dim=self.node_count,
                    inputs=[self.d_rhs, self.d_mb, self.d_unknown, self.d_rhs],
                    device=dev,
                )
            else:
                wp.launch(
                    matvec_kernel,
                    dim=self.node_count,
                    inputs=[self.d_boundary, self.d_unknown, self.d_cond_r_eff, self.d_cond_z_eff, self.nr, self.nz, self.d_mb],
                    device=dev,
                )
                wp.launch(
                    matvec_kernel,
                    dim=self.node_count,
                    inputs=[self.d_boundary, self.d_unknown, self.d_cond_r_vac, self.d_cond_z_vac, self.nr, self.nz, self.d_ax],
                    device=dev,
                )
                wp.launch(
                    ecsim_exact_sub_masked_kernel,
                    dim=self.node_count,
                    inputs=[self.d_mb, self.d_ax, self.d_unknown, self.d_mb],
                    device=dev,
                )
                wp.launch(
                    ecsim_exact_sub_masked_kernel,
                    dim=self.node_count,
                    inputs=[self.d_rhs, self.d_mb, self.d_unknown, self.d_rhs],
                    device=dev,
                )

        if self.mg is not None:
            self.mg.update_operator(self.d_cond_r_eff, self.d_cond_z_eff)

        wp.copy(self.d_x, self.d_phi_u_n)
        rhs_norm = sqrt(max(self._dot_f64(self.d_rhs, self.d_rhs), 0.0))
        tolerance = max(self.config.absolute_tolerance, self.config.relative_tolerance * rhs_norm)

        full_matvec(self.d_x, self.d_ax)
        wp.launch(
            ecsim_exact_sub_masked_kernel,
            dim=self.node_count,
            inputs=[self.d_rhs, self.d_ax, self.d_unknown, self.d_r],
            device=dev,
        )
        true_res = sqrt(max(self._dot_f64(self.d_r, self.d_r), 0.0))
        iters = 0
        restarts = 0
        window = self.config.fcg_window
        ring = self._ring

        while true_res > tolerance and iters < self.config.max_iterations and restarts <= 4:
            hist_len = 0
            d_hist: list[float] = []
            cur_norm = true_res
            while iters < self.config.max_iterations:
                iters += 1
                if self.mg is not None:
                    self.mg.precondition_device(self.d_r, self.d_z, cur_norm)
                else:
                    wp.launch(
                        ecsim_exact_jacobi_apply_kernel,
                        dim=self.node_count,
                        inputs=[self.d_r, self.d_vac_diag, self.d_mass_diag, self.d_unknown, self.d_z],
                        device=dev,
                    )
                slot = hist_len % ring
                p_cur = self._p_bufs[slot]
                q_cur = self._q_bufs[slot]
                wp.copy(p_cur, self.d_z)
                active_hist = min(hist_len, window)
                for h in range(active_hist):
                    idx = (hist_len - active_hist + h) % ring
                    beta = -self._dot_f64(self.d_z, self._q_bufs[idx]) / d_hist[h]
                    wp.launch(ecsim_exact_axpy_kernel, dim=self.node_count, inputs=[p_cur, beta, self._p_bufs[idx]], device=dev)
                full_matvec(p_cur, q_cur)
                denom = self._dot_f64(p_cur, q_cur)
                if not isfinite(denom) or denom <= 0.0:
                    wp.copy(p_cur, self.d_z)
                    full_matvec(p_cur, q_cur)
                    denom = self._dot_f64(p_cur, q_cur)
                    if not isfinite(denom) or denom <= 0.0:
                        raise PIC2DConvergenceError("WarpExactECsim FCG lost positive definiteness")
                    hist_len = 0
                    d_hist.clear()
                alpha = self._dot_f64(p_cur, self.d_r) / denom
                wp.launch(ecsim_exact_axpy_kernel, dim=self.node_count, inputs=[self.d_x, alpha, p_cur], device=dev)
                wp.launch(ecsim_exact_axpy_kernel, dim=self.node_count, inputs=[self.d_r, -alpha, q_cur], device=dev)
                cur_norm = sqrt(max(self._dot_f64(self.d_r, self.d_r), 0.0))
                if not isfinite(cur_norm):
                    raise PIC2DConvergenceError("WarpExactECsim residual became nonfinite")
                if cur_norm <= tolerance:
                    break
                hist_len += 1
                d_hist.append(denom)
                if len(d_hist) > window:
                    d_hist.pop(0)
            full_matvec(self.d_x, self.d_ax)
            wp.launch(
                ecsim_exact_sub_masked_kernel,
                dim=self.node_count,
                inputs=[self.d_rhs, self.d_ax, self.d_unknown, self.d_r],
                device=dev,
            )
            true_res = sqrt(max(self._dot_f64(self.d_r, self.d_r), 0.0))
            restarts += 1

        if not isfinite(true_res) or true_res > tolerance:
            raise PIC2DConvergenceError(
                f"WarpExactECsim failed to converge: true_residual={true_res:.3e}, tolerance={tolerance:.3e}, iterations={iters}"
            )

        wp.launch(
            apply_dirichlet_kernel,
            dim=self.node_count,
            inputs=[self.d_x, self.d_boundary, self.d_unknown, self.d_phi_theta],
            device=dev,
        )
        wp.launch(
            ecsim_exact_update_phi_kernel,
            dim=self.node_count,
            inputs=[
                self.d_phi_theta, self.d_phi_n, self.d_boundary, self.d_unknown,
                1.0 / theta, (1.0 - theta) / theta, self.d_phi_next,
            ],
            device=dev,
        )

        self.d_delta_q_j.zero_()
        reflect_flag = 1 if self.config.boundary_mode == "reflect" else 0
        new_particles: list[ParticleArrays] = []
        total_ke = 0.0
        total_absorbed = 0

        for sp in dev_species:
            if sp["count"] == 0:
                new_particles.append(sp["particles"].copy())
                continue
            wp.launch(
                ecsim_exact_push_kernel,
                dim=sp["count"],
                inputs=[
                    sp["r"], sp["z"], sp["vr"], sp["vt"], sp["vz"], sp["alive"], sp["count"],
                    sp["vhr"], sp["vht"], sp["vhz"],
                    sp["arr"], sp["arz"], sp["azz"], sp["atr"], sp["atz"],
                    self.d_phi_theta, self.d_top_plasma, self.d_plasma_cell,
                    grid.dr_m, grid.dz_m, grid.geometry.z_min_m, grid.geometry.domain_z_max_m, self.nr, self.nz,
                    sp["half_kick"], dt_s, sp["qw"], reflect_flag, self.d_delta_q_j,
                ],
                device=dev,
            )
            alive = sp["alive"].numpy().astype(bool)
            total_absorbed += int(np.count_nonzero(~alive))
            cs = sp["particles"].charge_state
            updated = ParticleArrays(
                sp["r"].numpy()[alive],
                sp["z"].numpy()[alive],
                sp["vr"].numpy()[alive],
                sp["vt"].numpy()[alive],
                sp["vz"].numpy()[alive],
                None if cs is None else cs[alive].copy(),
            )
            new_particles.append(updated)
            total_ke += nonrelativistic_kinetic_energy_j(sp["species"], updated)

        phi_next = self.d_phi_next.numpy().reshape(grid.node_shape).copy()
        delta_q_j = self.d_delta_q_j.numpy().reshape(grid.node_shape).copy()

        a_delta_phi = apply_operator(self.masks, phi_next - phi_n)
        cont_res = a_delta_phi - delta_q_j
        cont_res[~self.unknown_mask] = 0.0
        continuity_residual_l2 = float(np.linalg.norm(cont_res))
        charge_conservation_error_c = abs(float(np.sum(delta_q_j)))

        if self.tracked_charge_c is None:
            self.tracked_charge_c = apply_operator(self.masks, phi_n)
        self.tracked_charge_c = self.tracked_charge_c + delta_q_j
        gauss_diff = apply_operator(self.masks, phi_next) - self.tracked_charge_c
        gauss_diff[~self.unknown_mask] = 0.0
        gauss_residual_l2 = float(np.linalg.norm(gauss_diff))

        e_field = field_energy_j(self.masks, phi_next)
        diagnostics = ExactECsimStepDiagnostics(
            converged=True,
            iterations=iters,
            true_residual_l2=true_res,
            rhs_l2=rhs_norm,
            tolerance=tolerance,
            kinetic_energy_j=total_ke,
            field_energy_j=e_field,
            total_energy_j=total_ke + e_field,
            continuity_residual_l2=continuity_residual_l2,
            gauss_residual_l2=gauss_residual_l2,
            charge_conservation_error_c=charge_conservation_error_c,
            absorbed_count=total_absorbed,
        )
        return phi_next, new_particles, diagnostics


__all__ = [
    "ExactECsimConfig",
    "ExactECsimSolver2D",
    "ExactECsimStepDiagnostics",
    "WarpExactECsimSolver2D",
    "boris_rotation_components",
    "gradient_stencils",
    "nonrelativistic_kinetic_energy_j",
]
if wp is not None:
    __all__ += [
        "ecsim_exact_mass_diag_kernel",
        "ecsim_exact_matvec_kernel",
        "ecsim_exact_predict_kernel",
        "ecsim_exact_push_kernel",
    ]
