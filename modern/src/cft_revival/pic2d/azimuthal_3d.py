"""Quasi-3D / 3D3V Azimuthal Fourier-Mode Cylindrical Poisson Solver and PIC kernels.

Implements the azimuthal spectral decomposition architecture (FBPIC / WarpX-RZ)
for resolving 3D rotating spokes, Electron Cyclotron Drift Instability (ECDI)
azimuthal modes, and non-axisymmetric thruster physics at 2D-like computational
cost:

.. math::

    \\phi(r, z, \\theta) = \\operatorname{Re} \\sum_{m=0}^{M} \\hat{\\phi}_m(r, z) e^{i m_{\\mathrm{eff}} \\theta},
    \\qquad m_{\\mathrm{eff}} = \\frac{m}{f_{\\mathrm{sector}}},

where :math:`\\theta \\in [0, 2\\pi f_{\\mathrm{sector}})` is periodic over the
configured azimuthal sector.

For each azimuthal mode :math:`m = 0, 1, \\dots, M`, the 3D cylindrical Poisson
equation decouples exactly into an independent 2D :math:`(r, z)` real symmetric
positive-definite Helmholtz system:

.. math::

    -\\nabla_{rz} \\cdot (\\varepsilon \\nabla_{rz} \\hat{\\phi}_m)
    + \\frac{\\varepsilon m_{\\mathrm{eff}}^2}{r^2} \\hat{\\phi}_m = \\hat{\\rho}_m(r, z),

subject to exact cylindrical axis regularity:

* :math:`m = 0`: homogeneous Neumann :math:`\\partial \\hat{\\phi}_0 / \\partial r = 0` at :math:`r = 0`
  (reproducing the 2D axisymmetric :class:`~cft_revival.pic2d.poisson.Poisson2D`
  operator identically);
* :math:`m \\ge 1`: homogeneous Dirichlet :math:`\\hat{\\phi}_m(0, z) = 0` at :math:`r = 0`.

Also provides vectorized CPU 3D trilinear :math:`(r, z, \\theta)` PIC charge
deposition and field gathering with exact periodic :math:`\\theta` wraparound,
and Parseval-exact azimuthal mode energy spectrum diagnostics.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite, pi
from numbers import Real

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import SuperLU, splu

from .mesh import MeshMasks, cell_index
from .models import (
    EPSILON_0_F_PER_M,
    BoundaryPotentials,
    Grid2D,
    PIC2DConvergenceError,
    PIC2DValidationError,
)
from .poisson import apply_operator, boundary_potential_array

FIXED_POINT_BITS = 40
FIXED_POINT_SCALE = float(2**FIXED_POINT_BITS)


def _finite(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise PIC2DValidationError(f"{name} must be a real scalar, not {type(value).__name__}")
    converted = float(value)
    if not isfinite(converted):
        raise PIC2DValidationError(f"{name} must be finite")
    return converted


def _integer(name: str, value: object, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise PIC2DValidationError(f"{name} must be an integer")
    converted = int(value)
    if converted < minimum:
        raise PIC2DValidationError(f"{name} must be >= {minimum}")
    return converted


@dataclass(frozen=True, slots=True)
class AzimuthalModeConfig:
    """Configuration for quasi-3D azimuthal Fourier-mode expansion.

    Parameters
    ----------
    enabled:
        Opt-in flag (defaults to ``False`` for backward-compatible 2D configs).
        When ``False``, :class:`AzimuthalPoisson3D` restricts active solves to
        the axisymmetric ``m = 0`` mode.
    n_theta:
        Number of uniform azimuthal grid samples on ``[0, 2*pi*sector_fraction)``.
    max_mode:
        Maximum azimuthal harmonic index ``M`` retained in the solve
        (``0 <= max_mode <= n_theta // 2``).
    sector_fraction:
        Fraction of the full ``2*pi`` azimuth represented by the periodic sector
        (``0 < sector_fraction <= 1``; ``1.0`` is the full cylinder).
    """

    enabled: bool = False
    n_theta: int = 16
    max_mode: int = 4
    sector_fraction: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise PIC2DValidationError("azimuthal.enabled must be a bool")
        n_theta = _integer("n_theta", self.n_theta, 1)
        max_mode = _integer("max_mode", self.max_mode, 0)
        if max_mode > n_theta // 2:
            raise PIC2DValidationError(
                f"max_mode ({max_mode}) cannot exceed the Nyquist mode n_theta // 2 ({n_theta // 2})"
            )
        sector = _finite("sector_fraction", self.sector_fraction)
        if not (0.0 < sector <= 1.0):
            raise PIC2DValidationError("sector_fraction must lie in (0, 1]")
        object.__setattr__(self, "n_theta", n_theta)
        object.__setattr__(self, "max_mode", max_mode)
        object.__setattr__(self, "sector_fraction", sector)

    @property
    def theta_span_rad(self) -> float:
        """Angular span ``2 * pi * sector_fraction`` of the periodic sector."""

        return 2.0 * pi * self.sector_fraction

    @property
    def dtheta_rad(self) -> float:
        """Uniform azimuthal grid spacing in radians."""

        return self.theta_span_rad / self.n_theta

    @property
    def theta_rad(self) -> np.ndarray:
        """Azimuthal node coordinates of shape ``(n_theta,)`` in ``[0, theta_span_rad)``."""

        return np.arange(self.n_theta, dtype=np.float64) * self.dtheta_rad

    @property
    def active_max_mode(self) -> int:
        """Highest mode solved (``max_mode`` if enabled, else ``0``)."""

        return self.max_mode if self.enabled else 0

    def effective_mode_number(self, mode: int) -> float:
        """Effective physical wavenumber ``m / sector_fraction`` for harmonic ``mode``."""

        return float(mode) / self.sector_fraction

    def to_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "n_theta": self.n_theta,
            "max_mode": self.max_mode,
            "sector_fraction": self.sector_fraction,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "AzimuthalModeConfig":
        if not isinstance(data, Mapping):
            raise PIC2DValidationError("AzimuthalModeConfig.from_dict expects a mapping")
        allowed = {"enabled", "n_theta", "max_mode", "sector_fraction"}
        unknown = set(data.keys()) - allowed
        if unknown:
            raise PIC2DValidationError(f"unknown AzimuthalModeConfig keys: {sorted(unknown)}")
        return cls(
            enabled=data.get("enabled", False),  # type: ignore[arg-type]
            n_theta=data.get("n_theta", 16),  # type: ignore[arg-type]
            max_mode=data.get("max_mode", 4),  # type: ignore[arg-type]
            sector_fraction=data.get("sector_fraction", 1.0),  # type: ignore[arg-type]
        )


def _rfft_theta(values_3d: np.ndarray) -> np.ndarray:
    if values_3d.shape[-1] == 1:
        return values_3d.astype(np.complex128, copy=True)
    return np.fft.rfft(values_3d, axis=-1)


def _irfft_theta(modes_3d: np.ndarray, n_theta: int) -> np.ndarray:
    if n_theta == 1:
        return np.ascontiguousarray(modes_3d[..., :1].real, dtype=np.float64)
    return np.ascontiguousarray(np.fft.irfft(modes_3d, n=n_theta, axis=-1), dtype=np.float64)


def _permittivity_weighted_volume(masks: MeshMasks) -> np.ndarray:
    """Return ``epsilon * V_geom`` on every active node (shape ``(nr+1, nz+1)``)."""

    eps_vol = EPSILON_0_F_PER_M * masks.geometric_volume_m3.copy()
    if masks.has_dielectric:
        grid = masks.grid
        r = grid.r_m
        r_mid = 0.5 * (r[:-1] + r[1:])
        dz = grid.dz_m
        inner_geom = pi * (r_mid**2 - r[:-1] ** 2) * (0.5 * dz)
        outer_geom = pi * (r[1:] ** 2 - r_mid**2) * (0.5 * dz)
        diel_eps = masks.dielectric_relative_permittivity * EPSILON_0_F_PER_M
        diel_f = masks.dielectric_cell.astype(np.float64) * diel_eps
        nz = grid.axial_cells
        for dj in (0, 1):
            eps_vol[:-1, dj : nz + dj] += diel_f * inner_geom[:, None]
            eps_vol[1:, dj : nz + dj] += diel_f * outer_geom[:, None]
    return eps_vol


def _mode_mass_array(
    masks: MeshMasks,
    eps_vol: np.ndarray,
    mode: int,
    sector_fraction: float,
) -> np.ndarray:
    """Azimuthal Helmholtz diagonal mass term ``eps * V_geom * m_eff^2 / r^2``."""

    mass = np.zeros(masks.grid.node_shape, dtype=np.float64)
    if mode == 0:
        return mass
    m_eff = float(mode) / sector_fraction
    r = masks.grid.r_m
    mass[1:, :] = eps_vol[1:, :] * (m_eff**2) / (r[1:, None] ** 2)
    return mass


def _parseval_weights(n_theta: int, n_modes: int) -> np.ndarray:
    """Discrete Parseval weights ``c_m`` such that ``sum_m c_m |f_hat_m|^2 == mean_k |f_k|^2``."""

    weights = np.full(n_modes, 2.0 / (n_theta**2), dtype=np.float64)
    weights[0] = 1.0 / (n_theta**2)
    if n_theta % 2 == 0 and n_modes > n_theta // 2:
        weights[n_theta // 2] = 1.0 / (n_theta**2)
    return weights


def azimuthal_mode_energies(
    phi_3d: np.ndarray,
    *,
    masks: MeshMasks | None = None,
    sector_fraction: float = 1.0,
    max_mode: int | None = None,
) -> np.ndarray:
    """Compute the azimuthal mode energy spectrum for a 3D field ``phi_3d(r, z, theta)``.

    * When ``masks is None``: returns the exact Parseval :math:`L^2` spectral
      power per azimuthal mode ``m = 0 .. M``, satisfying
      ``sum_m P_m == mean_theta(sum_{r,z} phi_3d^2)`` when all modes up to
      ``n_theta // 2`` are included.
    * When ``masks`` is provided: returns the physical 3D electrostatic field
      energy :math:`W_m` (in joules) stored in each azimuthal mode ``m = 0 .. M``,
      satisfying exact Parseval conservation
      :math:`\\sum_m W_m = W_{\\mathrm{total,3D}}` and matching
      :func:`~cft_revival.pic2d.poisson.field_energy_j` for pure ``m = 0`` fields
      (scaled by ``sector_fraction``).
    """

    phi = np.asarray(phi_3d, dtype=np.float64)
    if phi.ndim != 3:
        raise PIC2DValidationError(f"phi_3d must be 3-D (nr+1, nz+1, n_theta), got shape {phi.shape}")
    if not np.isfinite(phi).all():
        raise PIC2DValidationError("phi_3d must contain only finite values")
    sector = _finite("sector_fraction", sector_fraction)
    if not (0.0 < sector <= 1.0):
        raise PIC2DValidationError("sector_fraction must lie in (0, 1]")
    n_theta = phi.shape[2]
    if n_theta < 1:
        raise PIC2DValidationError("phi_3d azimuthal dimension must be >= 1")
    nyquist = n_theta // 2
    if max_mode is None:
        m_hi = nyquist
    else:
        m_hi = _integer("max_mode", max_mode, 0)
        if m_hi > nyquist:
            raise PIC2DValidationError(f"max_mode ({m_hi}) exceeds n_theta // 2 ({nyquist})")

    modes = _rfft_theta(phi)
    n_out = m_hi + 1
    c_m = _parseval_weights(n_theta, n_out)

    if masks is None:
        energies = np.zeros(n_out, dtype=np.float64)
        for m in range(n_out):
            pm = modes[:, :, m]
            energies[m] = c_m[m] * float(np.sum(pm.real * pm.real + pm.imag * pm.imag))
        return energies

    if phi.shape[:2] != masks.grid.node_shape:
        raise PIC2DValidationError(
            f"phi_3d spatial shape {phi.shape[:2]} does not match mesh shape {masks.grid.node_shape}"
        )
    eps_vol = _permittivity_weighted_volume(masks)
    energies = np.zeros(n_out, dtype=np.float64)
    for m in range(n_out):
        pm = modes[:, :, m]
        diff_r = pm[:-1, :] - pm[1:, :]
        diff_z = pm[:, :-1] - pm[:, 1:]
        rz_quad = float(
            np.sum(masks.cond_r * (diff_r.real * diff_r.real + diff_r.imag * diff_r.imag))
            + np.sum(masks.cond_z * (diff_z.real * diff_z.real + diff_z.imag * diff_z.imag))
        )
        if m == 0:
            theta_quad = 0.0
        else:
            mass_m = _mode_mass_array(masks, eps_vol, m, sector)
            theta_quad = float(np.sum(mass_m * (pm.real * pm.real + pm.imag * pm.imag)))
        energies[m] = 0.5 * sector * c_m[m] * (rz_quad + theta_quad)
    return energies


@dataclass(frozen=True, slots=True)
class AzimuthalPoissonResult3D:
    """Output bundle from :class:`AzimuthalPoisson3D`."""

    phi_v: np.ndarray
    e_r_v_per_m: np.ndarray
    e_theta_v_per_m: np.ndarray
    e_z_v_per_m: np.ndarray
    phi_modes: np.ndarray
    mode_energies_j: np.ndarray
    max_mode_residual_l2: float
    mode_residuals_l2: tuple[float, ...]


class AzimuthalPoisson3D:
    """Exact decoupled azimuthal Fourier-mode cylindrical Poisson solver.

    Pre-assembles and LU-factorizes one real sparse 2D ``(r, z)`` Helmholtz
    matrix per retained azimuthal mode ``m = 0 .. active_max_mode`` so each 3D
    solve executes ``rfft`` along ``theta``, ``active_max_mode + 1`` fast 2D
    sparse triangular solves, spectral ``(E_r, E_theta, E_z)`` recovery, and
    ``irfft`` back to 3D.

    Parameters
    ----------
    masks:
        Axisymmetric ``(r, z)`` finite-volume mesh masks.
    config:
        Azimuthal mode configuration. Defaults to ``AzimuthalModeConfig(enabled=True)``.
    dirichlet_mask:
        Optional custom boolean mask of shape ``(nr+1, nz+1)`` specifying
        Dirichlet nodes (defaults to ``masks.dirichlet_node``).  For example,
        passing ``masks.dirichlet_node | masks.wall_node`` imposes Dirichlet
        conditions on the outer cylindrical boundary as well as the electrodes.
    relative_tolerance:
        Fail-closed true-residual tolerance contract per Fourier mode.
    """

    def __init__(
        self,
        masks: MeshMasks,
        config: AzimuthalModeConfig | None = None,
        *,
        dirichlet_mask: np.ndarray | None = None,
        relative_tolerance: float = 1.0e-10,
    ) -> None:
        self.masks = masks
        self.config = AzimuthalModeConfig(enabled=True) if config is None else config
        self.relative_tolerance = _finite("relative_tolerance", relative_tolerance)
        if self.relative_tolerance <= 0.0:
            raise PIC2DValidationError("relative_tolerance must be positive")

        active_node = masks.plasma_node | masks.dielectric_node
        if dirichlet_mask is None:
            d_mask = masks.dirichlet_node.copy()
        else:
            d_mask = np.asarray(dirichlet_mask, dtype=bool)
            if d_mask.shape != masks.grid.node_shape:
                raise PIC2DValidationError("dirichlet_mask shape must match mesh node_shape")
            d_mask = d_mask & active_node
        self.active_node = active_node
        self.dirichlet_mask = d_mask
        self.active_max_mode = self.config.active_max_mode
        self._eps_vol = _permittivity_weighted_volume(masks)

        self._unknown_masks: list[np.ndarray] = []
        self._mass_arrays: list[np.ndarray] = []
        self._lu_factors: list[SuperLU | None] = []

        for m in range(self.active_max_mode + 1):
            if m == 0:
                unknown_m = active_node & ~d_mask
            else:
                # Exact axis regularity: phi_m(r = 0, z) == 0 for every m >= 1.
                unknown_m = active_node & ~d_mask & ~masks.axis_node
            mass_m = _mode_mass_array(masks, self._eps_vol, m, self.config.sector_fraction)
            lu_m = self._factor_mode_matrix(unknown_m, mass_m)
            self._unknown_masks.append(unknown_m)
            self._mass_arrays.append(mass_m)
            self._lu_factors.append(lu_m)

    def _factor_mode_matrix(self, unknown: np.ndarray, mass: np.ndarray) -> SuperLU | None:
        count = int(np.count_nonzero(unknown))
        if count == 0:
            return None
        masks = self.masks
        nr, nz = masks.grid.cell_shape
        index = -np.ones(masks.grid.node_shape, dtype=np.int64)
        index[unknown] = np.arange(count, dtype=np.int64)

        diag_vals = masks.diagonal[unknown] + mass[unknown]
        if not np.all(diag_vals > 0.0) or not np.isfinite(diag_vals).all():
            raise PIC2DValidationError("mode Helmholtz diagonal must be finite and positive on unknowns")

        rows_list: list[np.ndarray] = [np.arange(count, dtype=np.int64)]
        cols_list: list[np.ndarray] = [np.arange(count, dtype=np.int64)]
        vals_list: list[np.ndarray] = [diag_vals]

        # Radial couplings between adjacent unknown nodes (i, j) <-> (i + 1, j)
        a_r = index[:-1, :]
        b_r = index[1:, :]
        valid_r = (a_r >= 0) & (b_r >= 0) & (masks.cond_r != 0.0)
        if np.any(valid_r):
            ar_idx = a_r[valid_r]
            br_idx = b_r[valid_r]
            cr_val = -masks.cond_r[valid_r]
            rows_list.extend((ar_idx, br_idx))
            cols_list.extend((br_idx, ar_idx))
            vals_list.extend((cr_val, cr_val))

        # Axial couplings between adjacent unknown nodes (i, j) <-> (i, j + 1)
        a_z = index[:, :-1]
        b_z = index[:, 1:]
        valid_z = (a_z >= 0) & (b_z >= 0) & (masks.cond_z != 0.0)
        if np.any(valid_z):
            az_idx = a_z[valid_z]
            bz_idx = b_z[valid_z]
            cz_val = -masks.cond_z[valid_z]
            rows_list.extend((az_idx, bz_idx))
            cols_list.extend((bz_idx, az_idx))
            vals_list.extend((cz_val, cz_val))

        matrix = sparse.csc_matrix(
            (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
            shape=(count, count),
            dtype=np.float64,
        )
        return splu(matrix)

    def _apply_mode_operator(self, mode: int, phi_m: np.ndarray) -> np.ndarray:
        out = apply_operator(self.masks, phi_m)
        if mode > 0:
            out = out + self._mass_arrays[mode] * phi_m
        return out

    def _electric_field_from_modes(
        self, phi_modes_full: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute ``(E_r, E_theta, E_z)`` in mode space and inverse-FFT to 3D."""

        masks = self.masks
        grid = masks.grid
        nr, nz = grid.cell_shape
        dr, dz = grid.dr_m, grid.dz_m
        plasma = masks.plasma_node
        n_theta = self.config.n_theta
        n_bins = phi_modes_full.shape[2]
        m_active = self.active_max_mode

        e_r_modes = np.zeros_like(phi_modes_full)
        e_theta_modes = np.zeros_like(phi_modes_full)
        e_z_modes = np.zeros_like(phi_modes_full)

        def _shifted_mask(di: int, dj: int) -> np.ndarray:
            out = np.zeros_like(plasma)
            src_i = slice(max(0, di), nr + 1 + min(0, di))
            dst_i = slice(max(0, -di), nr + 1 + min(0, -di))
            src_j = slice(max(0, dj), nz + 1 + min(0, dj))
            dst_j = slice(max(0, -dj), nz + 1 + min(0, -dj))
            out[dst_i, dst_j] = plasma[src_i, src_j]
            return out

        def _shifted_modes(values: np.ndarray, di: int, dj: int) -> np.ndarray:
            out = np.zeros_like(values)
            src_i = slice(max(0, di), nr + 1 + min(0, di))
            dst_i = slice(max(0, -di), nr + 1 + min(0, -di))
            src_j = slice(max(0, dj), nz + 1 + min(0, dj))
            dst_j = slice(max(0, -dj), nz + 1 + min(0, -dj))
            out[dst_i, dst_j, :] = values[src_i, src_j, :]
            return out

        active_slice = slice(0, m_active + 1)
        phi_act = phi_modes_full[:, :, active_slice]

        for axis, spacing, target_modes in ((0, dr, e_r_modes), (1, dz, e_z_modes)):
            step = (1, 0) if axis == 0 else (0, 1)
            plus1 = _shifted_mask(*step)
            minus1 = _shifted_mask(-step[0], -step[1])
            plus2 = _shifted_mask(2 * step[0], 2 * step[1])
            minus2 = _shifted_mask(-2 * step[0], -2 * step[1])
            p_p1 = _shifted_modes(phi_act, *step)
            p_m1 = _shifted_modes(phi_act, -step[0], -step[1])
            p_p2 = _shifted_modes(phi_act, 2 * step[0], 2 * step[1])
            p_m2 = _shifted_modes(phi_act, -2 * step[0], -2 * step[1])

            central = plasma & plus1 & minus1
            forward2 = plasma & plus1 & ~minus1 & plus2
            forward1 = plasma & plus1 & ~minus1 & ~plus2
            backward2 = plasma & minus1 & ~plus1 & minus2
            backward1 = plasma & minus1 & ~plus1 & ~minus2

            target = target_modes[:, :, active_slice]
            target[central, :] = -(p_p1[central, :] - p_m1[central, :]) / (2.0 * spacing)
            target[forward2, :] = -(-3.0 * phi_act[forward2, :] + 4.0 * p_p1[forward2, :] - p_p2[forward2, :]) / (
                2.0 * spacing
            )
            target[forward1, :] = -(p_p1[forward1, :] - phi_act[forward1, :]) / spacing
            target[backward2, :] = -(3.0 * phi_act[backward2, :] - 4.0 * p_m1[backward2, :] + p_m2[backward2, :]) / (
                2.0 * spacing
            )
            target[backward1, :] = -(phi_act[backward1, :] - p_m1[backward1, :]) / spacing

        # Exact cylindrical axis behavior per azimuthal mode and spectral E_theta
        r = grid.r_m
        nyquist_bin = n_theta // 2 if n_theta % 2 == 0 else -1
        for m in range(m_active + 1):
            if m == 0:
                e_r_modes[masks.axis_node, 0] = 0.0
                e_theta_modes[:, :, 0] = 0.0
                continue
            m_eff = self.config.effective_mode_number(m)
            is_dipole = abs(m_eff - 1.0) <= 1.0e-12
            if not is_dipole:
                e_r_modes[masks.axis_node, m] = 0.0
            if m == nyquist_bin:
                # Real Nyquist harmonic cos(pi * k) has identically zero grid derivative.
                e_theta_modes[:, :, m] = 0.0
                continue
            # Interior radial nodes (i >= 1): exact spectral E_theta = -(i * m_eff / r) * phi_m
            e_theta_modes[1:, :, m] = -(1j * m_eff / r[1:, None]) * phi_modes_full[1:, :, m]
            if is_dipole:
                # L'Hopital limit as r -> 0 for m_eff == 1: E_theta(0) = -i * dphi_1/dr(0) = +i * E_r(0).
                e_theta_modes[masks.axis_node, m] = 1j * m_eff * e_r_modes[masks.axis_node, m]
            else:
                e_theta_modes[masks.axis_node, m] = 0.0
            e_theta_modes[~plasma, m] = 0.0

        # Ensure zero outside plasma nodes for all components
        e_r_modes[~plasma, :] = 0.0
        e_theta_modes[~plasma, :] = 0.0
        e_z_modes[~plasma, :] = 0.0

        if n_bins != (n_theta // 2 + 1):  # pragma: no cover - defensive invariant
            raise PIC2DValidationError("unexpected spectral bin count")

        e_r = _irfft_theta(e_r_modes, n_theta)
        e_theta = _irfft_theta(e_theta_modes, n_theta)
        e_z = _irfft_theta(e_z_modes, n_theta)
        return e_r, e_theta, e_z

    def electric_field_3d(self, phi_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute 3D ``(E_r, E_theta, E_z)`` from a 3D potential array ``phi_3d``."""

        phi = np.asarray(phi_3d, dtype=np.float64)
        expected = (*self.masks.grid.node_shape, self.config.n_theta)
        if phi.shape != expected or not np.isfinite(phi).all():
            raise PIC2DValidationError(f"phi_3d must be finite with shape {expected}, got {phi.shape}")
        phi_modes_full = _rfft_theta(phi)
        if self.active_max_mode + 1 < phi_modes_full.shape[2]:
            phi_modes_full[:, :, self.active_max_mode + 1 :] = 0.0
        return self._electric_field_from_modes(phi_modes_full)

    def mode_energies_j(self, phi_3d: np.ndarray) -> np.ndarray:
        """Electrostatic field energy (joules) in each retained mode ``0 .. active_max_mode``."""

        return azimuthal_mode_energies(
            phi_3d,
            masks=self.masks,
            sector_fraction=self.config.sector_fraction,
            max_mode=self.active_max_mode,
        )

    def solve(
        self,
        rho_3d: np.ndarray,
        potentials: BoundaryPotentials | None = None,
        *,
        boundary_phi_3d: np.ndarray | None = None,
        extra_source_3d: np.ndarray | None = None,
    ) -> AzimuthalPoissonResult3D:
        """Solve the 3D cylindrical Poisson equation for volume charge density ``rho_3d``.

        Parameters
        ----------
        rho_3d:
            Volume charge density in :math:`\\mathrm{C/m^3}` with shape
            ``(nr + 1, nz + 1, n_theta)``.
        potentials:
            Axisymmetric electrode boundary potentials (enters ``m = 0`` only).
            Mutually exclusive with ``boundary_phi_3d``.
        boundary_phi_3d:
            Arbitrary 3D Dirichlet potential values of shape
            ``(nr + 1, nz + 1, n_theta)`` applied on ``self.dirichlet_mask``.
            Mutually exclusive with ``potentials``.
        extra_source_3d:
            Optional additional integrated nodal source (in full-ring coulombs,
            e.g. wall surface charge ``sigma * A_wall``) with shape
            ``(nr + 1, nz + 1, n_theta)``.
        """

        if potentials is not None and boundary_phi_3d is not None:
            raise PIC2DValidationError("specify at most one of potentials or boundary_phi_3d")

        expected_shape = (*self.masks.grid.node_shape, self.config.n_theta)
        rho = np.asarray(rho_3d, dtype=np.float64)
        if rho.shape != expected_shape or not np.isfinite(rho).all():
            raise PIC2DValidationError(
                f"rho_3d must be finite with shape {expected_shape}, got {rho.shape}"
            )

        source_3d = np.where(
            self.masks.plasma_node[:, :, None],
            rho * self.masks.geometric_volume_m3[:, :, None],
            0.0,
        )
        if extra_source_3d is not None:
            extra = np.asarray(extra_source_3d, dtype=np.float64)
            if extra.shape != expected_shape or not np.isfinite(extra).all():
                raise PIC2DValidationError(
                    f"extra_source_3d must be finite with shape {expected_shape}"
                )
            source_3d = source_3d + extra

        n_theta = self.config.n_theta
        n_bins = n_theta // 2 + 1
        source_modes = _rfft_theta(source_3d)

        if boundary_phi_3d is not None:
            bc_3d = np.asarray(boundary_phi_3d, dtype=np.float64)
            if bc_3d.shape != expected_shape or not np.isfinite(bc_3d).all():
                raise PIC2DValidationError(
                    f"boundary_phi_3d must be finite with shape {expected_shape}"
                )
            bc_masked = np.where(self.dirichlet_mask[:, :, None], bc_3d, 0.0)
            bc_modes = _rfft_theta(bc_masked)
        elif potentials is not None:
            bc_2d = boundary_potential_array(self.masks, potentials)
            bc_2d = np.where(self.dirichlet_mask, bc_2d, 0.0)
            bc_modes = np.zeros((*self.masks.grid.node_shape, n_bins), dtype=np.complex128)
            bc_modes[:, :, 0] = float(n_theta) * bc_2d
        else:
            bc_modes = np.zeros((*self.masks.grid.node_shape, n_bins), dtype=np.complex128)

        phi_modes_full = np.zeros((*self.masks.grid.node_shape, n_bins), dtype=np.complex128)
        residuals: list[float] = []
        nyquist_bin = n_theta // 2 if n_theta % 2 == 0 else -1

        for m in range(self.active_max_mode + 1):
            unknown_m = self._unknown_masks[m]
            lu_m = self._lu_factors[m]

            bc_m = bc_modes[:, :, m].copy()
            bc_m[~self.dirichlet_mask] = 0.0
            if m >= 1:
                # Axis regularity overrides any non-zero m >= 1 value on r = 0.
                bc_m[self.masks.axis_node] = 0.0
            if m == 0 or m == nyquist_bin:
                bc_m = bc_m.real.astype(np.complex128)

            phi_m = bc_m.copy()
            if lu_m is not None:
                rhs_full = source_modes[:, :, m] - self._apply_mode_operator(m, bc_m)
                rhs_u = rhs_full[unknown_m]
                if m == 0 or m == nyquist_bin:
                    sol_u = lu_m.solve(np.ascontiguousarray(rhs_u.real, dtype=np.float64)).astype(
                        np.complex128
                    )
                else:
                    rhs_pair = np.column_stack((rhs_u.real, rhs_u.imag))
                    sol_pair = lu_m.solve(rhs_pair)
                    sol_u = sol_pair[:, 0] + 1j * sol_pair[:, 1]
                phi_m[unknown_m] = sol_u

                res_full = source_modes[:, :, m] - self._apply_mode_operator(m, phi_m)
                res_u = res_full[unknown_m]
                res_l2 = float(np.linalg.norm(res_u))
                rhs_l2 = float(np.linalg.norm(rhs_u))
                tol = self.relative_tolerance * max(rhs_l2, 1.0e-30)
                if not isfinite(res_l2) or (rhs_l2 > 0.0 and res_l2 > tol):
                    raise PIC2DConvergenceError(
                        f"AzimuthalPoisson3D mode m={m} failed residual contract: "
                        f"residual={res_l2:.3e} > tol={tol:.3e}"
                    )
                residuals.append(res_l2)
            else:
                residuals.append(0.0)

            phi_modes_full[:, :, m] = phi_m

        phi_v = _irfft_theta(phi_modes_full, n_theta)
        if not np.isfinite(phi_v).all():
            raise PIC2DConvergenceError("AzimuthalPoisson3D produced nonfinite potential")

        e_r, e_theta, e_z = self._electric_field_from_modes(phi_modes_full)
        mode_energies = self.mode_energies_j(phi_v)
        max_res = max(residuals) if residuals else 0.0
        return AzimuthalPoissonResult3D(
            phi_v=phi_v,
            e_r_v_per_m=e_r,
            e_theta_v_per_m=e_theta,
            e_z_v_per_m=e_z,
            phi_modes=phi_modes_full[:, :, : self.active_max_mode + 1].copy(),
            mode_energies_j=mode_energies,
            max_mode_residual_l2=max_res,
            mode_residuals_l2=tuple(residuals),
        )

    def solve_deposited_charge(
        self,
        node_charge_3d_c: np.ndarray,
        potentials: BoundaryPotentials | None = None,
        *,
        boundary_phi_3d: np.ndarray | None = None,
        wall_surface_charge_3d_c: np.ndarray | None = None,
    ) -> AzimuthalPoissonResult3D:
        """Convert 3D trilinear deposited nodal charges (coulombs per wedge) to ``rho_3d`` and solve."""

        rho_3d = charge_to_density_3d(
            self.masks,
            node_charge_3d_c,
            sector_fraction=self.config.sector_fraction,
        )
        extra_source_3d: np.ndarray | None = None
        if wall_surface_charge_3d_c is not None:
            surf = np.asarray(wall_surface_charge_3d_c, dtype=np.float64)
            expected = (*self.masks.grid.node_shape, self.config.n_theta)
            if surf.shape != expected or not np.isfinite(surf).all():
                raise PIC2DValidationError(
                    f"wall_surface_charge_3d_c must be finite with shape {expected}"
                )
            # Each wedge represents sector_fraction / n_theta of the full 2*pi ring.
            extra_source_3d = surf * (self.config.n_theta / self.config.sector_fraction)
        return self.solve(
            rho_3d,
            potentials=potentials,
            boundary_phi_3d=boundary_phi_3d,
            extra_source_3d=extra_source_3d,
        )


def charge_to_density_3d(
    masks: MeshMasks,
    node_charge_3d_c: np.ndarray,
    *,
    sector_fraction: float = 1.0,
) -> np.ndarray:
    """Convert 3D deposited nodal charges (C per azimuthal wedge) into charge density (C/m^3)."""

    charge = np.asarray(node_charge_3d_c, dtype=np.float64)
    if charge.ndim != 3 or charge.shape[:2] != masks.grid.node_shape:
        raise PIC2DValidationError(
            f"node_charge_3d_c must have shape ({masks.grid.node_shape[0]}, {masks.grid.node_shape[1]}, n_theta)"
        )
    if not np.isfinite(charge).all():
        raise PIC2DValidationError("node_charge_3d_c must be finite")
    sector = _finite("sector_fraction", sector_fraction)
    if not (0.0 < sector <= 1.0):
        raise PIC2DValidationError("sector_fraction must lie in (0, 1]")
    n_theta = charge.shape[2]
    if n_theta < 1:
        raise PIC2DValidationError("azimuthal dimension must be >= 1")
    wedge_shape_vol = (sector / n_theta) * masks.shape_volume_m3
    rho = np.zeros_like(charge)
    plasma = masks.plasma_node
    rho[plasma, :] = charge[plasma, :] / wedge_shape_vol[plasma, None]
    return rho


def _trilinear_indices_and_weights(
    grid: Grid2D,
    r_m: np.ndarray,
    z_m: np.ndarray,
    theta_rad: np.ndarray,
    *,
    n_theta: int,
    sector_fraction: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
]:
    r = np.asarray(r_m, dtype=np.float64)
    z = np.asarray(z_m, dtype=np.float64)
    theta = np.asarray(theta_rad, dtype=np.float64)
    if r.ndim != 1 or z.ndim != 1 or theta.ndim != 1 or not (r.shape == z.shape == theta.shape):
        raise PIC2DValidationError("r_m, z_m, and theta_rad must be 1-D arrays of equal length")
    if not (np.isfinite(r).all() and np.isfinite(z).all() and np.isfinite(theta).all()):
        raise PIC2DValidationError("particle coordinates must be finite")
    if r.size and np.any(r < 0.0):
        raise PIC2DValidationError("particle radius must be non-negative")
    n_t = _integer("n_theta", n_theta, 1)
    sector = _finite("sector_fraction", sector_fraction)
    if not (0.0 < sector <= 1.0):
        raise PIC2DValidationError("sector_fraction must lie in (0, 1]")

    i, j, s, t = cell_index(grid, r, z)
    theta_span = 2.0 * pi * sector
    dtheta = theta_span / n_t
    theta_wrapped = np.mod(theta, theta_span)
    # Guard against float64 rounding of negative tiny values to theta_span.
    theta_wrapped = np.where(theta_wrapped >= theta_span, 0.0, theta_wrapped)
    ft = theta_wrapped / dtheta
    k0 = np.floor(ft).astype(np.int64) % n_t
    u = ft - np.floor(ft)
    u = np.clip(u, 0.0, 1.0)
    k1 = (k0 + 1) % n_t

    om_s = 1.0 - s
    om_t = 1.0 - t
    om_u = 1.0 - u
    w000 = om_s * om_t * om_u
    w100 = s * om_t * om_u
    w010 = om_s * t * om_u
    w110 = s * t * om_u
    w001 = om_s * om_t * u
    w101 = s * om_t * u
    w011 = om_s * t * u
    w111 = s * t * u
    return i, j, k0, k1, (w000, w100, w010, w110, w001, w101, w011, w111)


def deposit_charge_3d_cpu(
    grid: Grid2D,
    r_m: np.ndarray,
    z_m: np.ndarray,
    theta_rad: np.ndarray,
    particle_charge_c: np.ndarray | float,
    *,
    n_theta: int,
    sector_fraction: float = 1.0,
    fixed_point: bool = False,
) -> np.ndarray:
    """Exact 3D trilinear ``(r, z, theta)`` PIC charge deposition with periodic ``theta`` wrapping.

    Parameters
    ----------
    grid:
        2D ``(r, z)`` mesh definition.
    r_m, z_m, theta_rad:
        1-D particle cylindrical coordinates. ``theta_rad`` wraps periodically
        into ``[0, 2 * pi * sector_fraction)``.
    particle_charge_c:
        Scalar per-macro-particle charge (``q * W``) or 1-D per-particle charge
        array in coulombs.
    n_theta:
        Number of azimuthal grid planes.
    sector_fraction:
        Azimuthal sector fraction in ``(0, 1]``.
    fixed_point:
        When ``True``, quantizes trilinear weights to ``2**-40`` integers for
        summation-order-independent deposition (requires scalar ``particle_charge_c``
        or uniform quantum scaling).

    Returns
    -------
    np.ndarray
        Deposited nodal charge array of shape ``(nr + 1, nz + 1, n_theta)`` in coulombs.
    """

    i, j, k0, k1, weights = _trilinear_indices_and_weights(
        grid, r_m, z_m, theta_rad, n_theta=n_theta, sector_fraction=sector_fraction
    )
    n_t = int(n_theta)
    shape = (*grid.node_shape, n_t)
    n_part = i.shape[0]
    if n_part == 0:
        return np.zeros(shape, dtype=np.float64)

    q_arr = np.asarray(particle_charge_c, dtype=np.float64)
    if q_arr.ndim == 0:
        q_scalar = float(q_arr)
        if not isfinite(q_scalar):
            raise PIC2DValidationError("particle_charge_c must be finite")
        q_vec: np.ndarray | None = None
    elif q_arr.ndim == 1 and q_arr.shape[0] == n_part:
        if not np.isfinite(q_arr).all():
            raise PIC2DValidationError("particle_charge_c must contain only finite values")
        q_scalar = 1.0
        q_vec = q_arr
    else:
        raise PIC2DValidationError("particle_charge_c must be a scalar or 1-D array matching particle count")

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
            counts = np.rint(w * FIXED_POINT_SCALE).astype(np.int64)
            np.add.at(acc, (i + di, j + dj, kk), counts)
        return acc.astype(np.float64) * (q_scalar / FIXED_POINT_SCALE)

    charge = np.zeros(shape, dtype=np.float64)
    scale = q_scalar if q_vec is None else q_vec
    for di, dj, kk, w in corners:
        np.add.at(charge, (i + di, j + dj, kk), w * scale)
    return charge


def gather_scalar_3d_cpu(
    grid: Grid2D,
    field_3d: np.ndarray,
    r_m: np.ndarray,
    z_m: np.ndarray,
    theta_rad: np.ndarray,
    *,
    sector_fraction: float = 1.0,
) -> np.ndarray:
    """Exact 3D trilinear gather of a scalar field ``(nr + 1, nz + 1, n_theta)``."""

    arr = np.asarray(field_3d, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[:2] != grid.node_shape or arr.shape[2] < 1:
        raise PIC2DValidationError(
            f"field_3d must have shape ({grid.node_shape[0]}, {grid.node_shape[1]}, n_theta)"
        )
    if not np.isfinite(arr).all():
        raise PIC2DValidationError("field_3d must be finite")
    n_theta = arr.shape[2]
    i, j, k0, k1, (w000, w100, w010, w110, w001, w101, w011, w111) = _trilinear_indices_and_weights(
        grid, r_m, z_m, theta_rad, n_theta=n_theta, sector_fraction=sector_fraction
    )
    return (
        w000 * arr[i, j, k0]
        + w100 * arr[i + 1, j, k0]
        + w010 * arr[i, j + 1, k0]
        + w110 * arr[i + 1, j + 1, k0]
        + w001 * arr[i, j, k1]
        + w101 * arr[i + 1, j, k1]
        + w011 * arr[i, j + 1, k1]
        + w111 * arr[i + 1, j + 1, k1]
    )


def gather_field_3d_cpu(
    grid: Grid2D,
    e_r: np.ndarray,
    e_theta: np.ndarray,
    e_z: np.ndarray,
    r_m: np.ndarray,
    z_m: np.ndarray,
    theta_rad: np.ndarray,
    *,
    sector_fraction: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 3D trilinear ``(r, z, theta)`` gather of ``(E_r, E_theta, E_z)`` with periodic ``theta`` wrapping."""

    er = np.asarray(e_r, dtype=np.float64)
    et = np.asarray(e_theta, dtype=np.float64)
    ez = np.asarray(e_z, dtype=np.float64)
    if er.ndim != 3 or er.shape[:2] != grid.node_shape or er.shape[2] < 1:
        raise PIC2DValidationError(
            f"e_r must have shape ({grid.node_shape[0]}, {grid.node_shape[1]}, n_theta)"
        )
    if et.shape != er.shape or ez.shape != er.shape:
        raise PIC2DValidationError("e_r, e_theta, and e_z must have identical 3-D shapes")
    if not (np.isfinite(er).all() and np.isfinite(et).all() and np.isfinite(ez).all()):
        raise PIC2DValidationError("electric field arrays must be finite")

    n_theta = er.shape[2]
    i, j, k0, k1, (w000, w100, w010, w110, w001, w101, w011, w111) = _trilinear_indices_and_weights(
        grid, r_m, z_m, theta_rad, n_theta=n_theta, sector_fraction=sector_fraction
    )

    def _interp(field: np.ndarray) -> np.ndarray:
        return (
            w000 * field[i, j, k0]
            + w100 * field[i + 1, j, k0]
            + w010 * field[i, j + 1, k0]
            + w110 * field[i + 1, j + 1, k0]
            + w001 * field[i, j, k1]
            + w101 * field[i + 1, j, k1]
            + w011 * field[i, j + 1, k1]
            + w111 * field[i + 1, j + 1, k1]
        )

    return _interp(er), _interp(et), _interp(ez)


__all__ = [
    "AzimuthalModeConfig",
    "AzimuthalPoisson3D",
    "AzimuthalPoissonResult3D",
    "azimuthal_mode_energies",
    "charge_to_density_3d",
    "deposit_charge_3d_cpu",
    "gather_field_3d_cpu",
    "gather_scalar_3d_cpu",
]
