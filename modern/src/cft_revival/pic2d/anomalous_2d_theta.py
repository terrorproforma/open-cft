"""First-principles 2D-3V (z, theta) GPU/CPU electrostatic PIC solver for the
Electron Cyclotron Drift Instability (ECDI) and anomalous cross-field electron mobility.

Implements the canonical axial-azimuthal E x B kinetic model of Lafleur et al.
(Phys. Plasmas 23, 053503, 2016) and Charoy et al. (Plasma Sources Sci. Technol.
28, 105010, 2019) to compute self-consistent azimuthal wave spectra E_theta(z, theta, t),
wave-particle friction R_{e,theta}(z) = -e <delta n_e * delta E_theta>, effective
anomalous collision frequency nu_an(z), and dimensionless Bohm parameter
alpha_eff(z) = nu_an(z) / omega_ce(z).

Two boundary modes are supported:
  * ``periodic_z=True`` (Lafleur 2016 local homogeneous E x B box): periodic in both
    axial z and azimuthal y = R * theta with applied axial field E_z0 and radial B_r.
    Exact 2D spectral rFFT Poisson solve.
  * ``periodic_z=False`` (Charoy 2019 LANDMARK axial-azimuthal thruster model):
    Dirichlet anode/cathode boundaries in z, periodic in y, arbitrary axial magnetic
    barrier B_r(z) (including profiles sampled directly from CFT MagneticFieldMap),
    exact 1D rFFT-in-y + vectorized Thomas tridiagonal-in-z Poisson solve.

Particle deposition and relativistic Boris push run on CUDA Warp (GPU) when
available, with a matching NumPy CPU reference path.  Uses Lewis (1970)
energy-conserving staggered edge-field gather (exact -grad phi_h) to suppress
finite-grid heating.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, pi, sqrt
from typing import Any, Literal

import numpy as np

from .fields import MagneticFieldMap
from .models import (
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_PER_M,
    EV_J,
    XENON_MASS_KG,
    PIC2DValidationError,
)
from .sensitivity import ANOMALOUS_MODEL_ROTATION, AnomalousCollisionConfig

try:
    import warp as wp
except (ImportError, RuntimeError):  # pragma: no cover
    wp = None  # type: ignore[assignment]


if wp is not None:
    F64 = wp.float64

    @wp.kernel
    def _deposit_zy_kernel(
        z: wp.array(dtype=F64),
        y: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        n_part: int,
        dz: F64,
        dy: F64,
        nz: int,
        ny: int,
        periodic_z: int,
        q_weight: F64,
        out_grid: wp.array(dtype=F64),
    ):
        p = wp.tid()
        if p >= n_part or alive[p] == 0:
            return
        fz = z[p] / dz
        fy = y[p] / dy
        iz = int(wp.floor(fz))
        iy = int(wp.floor(fy))
        sz = fz - F64(iz)
        sy = fy - F64(iy)
        if periodic_z != 0:
            iz0 = ((iz % nz) + nz) % nz
            iz1 = (iz0 + 1) % nz
            nz_nodes = nz
        else:
            iz0 = wp.clamp(iz, 0, nz - 1)
            iz1 = iz0 + 1
            nz_nodes = nz + 1
        iy0 = ((iy % ny) + ny) % ny
        iy1 = (iy0 + 1) % ny
        w00 = (F64(1.0) - sz) * (F64(1.0) - sy) * q_weight
        w10 = sz * (F64(1.0) - sy) * q_weight
        w01 = (F64(1.0) - sz) * sy * q_weight
        w11 = sz * sy * q_weight
        if iz0 < nz_nodes:
            wp.atomic_add(out_grid, iz0 * ny + iy0, w00)
            wp.atomic_add(out_grid, iz0 * ny + iy1, w01)
        if iz1 < nz_nodes:
            wp.atomic_add(out_grid, iz1 * ny + iy0, w10)
            wp.atomic_add(out_grid, iz1 * ny + iy1, w11)

    @wp.kernel
    def _push_zy_kernel(
        z: wp.array(dtype=F64),
        y: wp.array(dtype=F64),
        vx: wp.array(dtype=F64),
        vy: wp.array(dtype=F64),
        vz: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        n_part: int,
        phi: wp.array(dtype=F64),
        bx_profile: wp.array(dtype=F64),
        ez_ext: F64,
        dz: F64,
        dy: F64,
        lz: F64,
        ly: F64,
        nz: int,
        ny: int,
        periodic_z: int,
        qm: F64,
        dt: F64,
    ):
        p = wp.tid()
        if p >= n_part or alive[p] == 0:
            return
        zp = z[p]
        yp = y[p]
        fz = zp / dz
        fy = yp / dy
        iz = int(wp.floor(fz))
        iy = int(wp.floor(fy))
        sz = fz - F64(iz)
        sy = fy - F64(iy)
        if periodic_z != 0:
            iz0 = ((iz % nz) + nz) % nz
            iz1 = (iz0 + 1) % nz
        else:
            iz0 = wp.clamp(iz, 0, nz - 1)
            iz1 = iz0 + 1
        iy0 = ((iy % ny) + ny) % ny
        iy1 = (iy0 + 1) % ny

        # Lewis (1970) energy-conserving staggered edge-field gather: exact -grad(phi_h)
        p00 = phi[iz0 * ny + iy0]
        p10 = phi[iz1 * ny + iy0]
        p01 = phi[iz0 * ny + iy1]
        p11 = phi[iz1 * ny + iy1]
        ez = ez_ext - ((F64(1.0) - sy) * (p10 - p00) + sy * (p11 - p01)) / dz
        ey = -((F64(1.0) - sz) * (p01 - p00) + sz * (p11 - p10)) / dy
        bx = (F64(1.0) - sz) * bx_profile[iz0] + sz * bx_profile[iz1]

        # Non-relativistic Boris push in (x, y, z) with E = (0, ey, ez), B = (bx, 0, 0)
        hk = F64(0.5) * qm * dt
        vxm = vx[p]
        vym = vy[p] + hk * ey
        vzm = vz[p] + hk * ez
        tx = hk * bx
        sx = F64(2.0) * tx / (F64(1.0) + tx * tx)
        # v' = v- + v- x (tx, 0, 0) = (vx-, vy- + vz-*tx, vz- - vy-*tx)
        vyp = vym + vzm * tx
        vzp = vzm - vym * tx
        # v+ = v- + v' x (sx, 0, 0) = (vx-, vy- + vzp*sx, vz- - vyp*sx)
        vxp = vxm
        vy_plus = vym + vzp * sx
        vz_plus = vzm - vyp * sx
        vxn = vxp
        vyn = vy_plus + hk * ey
        vzn = vz_plus + hk * ez

        zn = zp + vzn * dt
        yn = yp + vyn * dt
        # Wrap periodic azimuthal y into [0, ly)
        yn = yn - ly * wp.floor(yn / ly)
        if periodic_z != 0:
            zn = zn - lz * wp.floor(zn / lz)
        else:
            if zn < F64(0.0) or zn >= lz:
                alive[p] = 0
                return
        z[p] = zn
        y[p] = yn
        vx[p] = vxn
        vy[p] = vyn
        vz[p] = vzn


@dataclass(frozen=True, slots=True)
class ECDIConfig:
    """Configuration for a 2D-3V (z, theta) E x B ECDI kinetic simulation."""

    lz_m: float = 1.0e-2
    ly_m: float = 5.0e-3
    nz: int = 64
    ny: int = 128
    dt_s: float = 5.0e-12
    steps: int = 2000
    diagnostic_interval: int = 25
    initial_density_per_m3: float = 1.0e17
    electron_temperature_ev: float = 5.0
    ion_temperature_ev: float = 0.2
    particles_per_cell: int = 32
    ion_mass_kg: float = XENON_MASS_KG
    # Out-of-plane radial magnetic field B_r (scalar T or 1-D axial profile length nz / nz+1)
    b_r_t: float | tuple[float, ...] = 0.02
    # Applied axial electric field in periodic_z=True mode (V/m)
    applied_ez_v_per_m: float = 1.5e4
    # Boundary potentials in periodic_z=False mode (V)
    anode_v: float = 200.0
    cathode_v: float = 0.0
    periodic_z: bool = True
    # In periodic_z=True mode, exclude uniform external E_z0 from ions (Lafleur 2016)
    ion_feels_external_ez: bool = False
    # Optional weak neutral elastic collision frequency (1/s) for steady saturation
    electron_neutral_nu_per_s: float = 0.0
    # Fraction of simulation tail used to time-average saturated anomalous transport
    saturation_tail_fraction: float = 0.4
    seed: int = 0

    def __post_init__(self) -> None:
        if not isfinite(self.lz_m) or self.lz_m <= 0.0:
            raise PIC2DValidationError("lz_m must be positive")
        if not isfinite(self.ly_m) or self.ly_m <= 0.0:
            raise PIC2DValidationError("ly_m must be positive")
        if self.nz < 4 or self.ny < 8:
            raise PIC2DValidationError("nz >= 4 and ny >= 8 required")
        if not isfinite(self.dt_s) or self.dt_s <= 0.0:
            raise PIC2DValidationError("dt_s must be positive")
        if self.steps < 1 or self.diagnostic_interval < 1:
            raise PIC2DValidationError("steps and diagnostic_interval must be >= 1")
        if not isfinite(self.initial_density_per_m3) or self.initial_density_per_m3 <= 0.0:
            raise PIC2DValidationError("initial_density_per_m3 must be positive")
        if not isfinite(self.electron_temperature_ev) or self.electron_temperature_ev <= 0.0:
            raise PIC2DValidationError("electron_temperature_ev must be positive")
        if not isfinite(self.ion_temperature_ev) or self.ion_temperature_ev < 0.0:
            raise PIC2DValidationError("ion_temperature_ev must be non-negative")
        if self.particles_per_cell < 1:
            raise PIC2DValidationError("particles_per_cell must be >= 1")
        if not (0.0 < self.saturation_tail_fraction <= 1.0):
            raise PIC2DValidationError("saturation_tail_fraction must lie in (0, 1]")

    @property
    def dz_m(self) -> float:
        return self.lz_m / self.nz

    @property
    def dy_m(self) -> float:
        return self.ly_m / self.ny

    @property
    def nz_nodes(self) -> int:
        return self.nz if self.periodic_z else self.nz + 1

    def b_r_profile_t(self) -> np.ndarray:
        n_nodes = self.nz_nodes
        if isinstance(self.b_r_t, (int, float)):
            return np.full(n_nodes, float(self.b_r_t), dtype=np.float64)
        arr = np.asarray(self.b_r_t, dtype=np.float64)
        if arr.size == n_nodes:
            return arr.copy()
        x_src = np.linspace(0.0, 1.0, arr.size)
        x_dst = np.linspace(0.0, 1.0, n_nodes)
        return np.interp(x_dst, x_src, arr)


@dataclass(frozen=True, slots=True)
class ECDIResult:
    """First-principles anomalous transport observables from a (z, theta) ECDI run."""

    config: ECDIConfig
    backend: str
    z_m: np.ndarray
    time_s: np.ndarray
    wave_energy_ey_j_per_m: np.ndarray
    rms_ey_v_per_m: np.ndarray
    mean_vz_e_m_per_s: np.ndarray
    mean_vy_e_m_per_s: np.ndarray
    friction_force_n_per_m3: np.ndarray  # R_{ey}(z) = -e <dn_e * dE_y> averaged over saturated tail
    nu_anomalous_profile_per_s: np.ndarray
    alpha_eff_profile: np.ndarray
    alpha_eff_mean: float
    alpha_mobility_mean: float
    ky_per_m: np.ndarray
    ey_power_spectrum: np.ndarray
    dominant_ky_per_m: float
    dominant_wavelength_m: float
    theoretical_ecdi_ky_per_m: float
    final_phi_v: np.ndarray
    final_ey_v_per_m: np.ndarray
    final_ne_per_m3: np.ndarray
    wall_s: float

    def to_anomalous_config(
        self,
        *,
        model: str = ANOMALOUS_MODEL_ROTATION,
        min_alpha: float = 1.0e-4,
        max_alpha: float = 0.5,
    ) -> AnomalousCollisionConfig:
        """Convert the extracted first-principles alpha_eff into a PIC2D AnomalousCollisionConfig."""

        alpha = float(np.clip(self.alpha_eff_mean, min_alpha, max_alpha))
        return AnomalousCollisionConfig(alpha=alpha, model=model)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "wall_s": self.wall_s,
            "steps": self.config.steps,
            "time_ns": float(self.time_s[-1] * 1e9) if self.time_s.size else 0.0,
            "alpha_eff_friction": self.alpha_eff_mean,
            "alpha_eff_mobility": self.alpha_mobility_mean,
            "rms_ey_peak_v_per_m": float(np.max(self.rms_ey_v_per_m)) if self.rms_ey_v_per_m.size else 0.0,
            "rms_ey_final_v_per_m": float(self.rms_ey_v_per_m[-1]) if self.rms_ey_v_per_m.size else 0.0,
            "dominant_ky_per_m": self.dominant_ky_per_m,
            "dominant_wavelength_mm": self.dominant_wavelength_m * 1e3,
            "theoretical_ecdi_ky_per_m": self.theoretical_ecdi_ky_per_m,
            "mean_friction_n_per_m3": float(np.mean(self.friction_force_n_per_m3)),
            "mean_nu_anomalous_per_s": float(np.mean(self.nu_anomalous_profile_per_s)),
        }


def solve_poisson_periodic_2d(rho_c_per_m3: np.ndarray, dz: float, dy: float) -> np.ndarray:
    """Exact 2D periodic discrete Poisson solve via rFFT2 using exact 5-point eigenvalues."""

    nz, ny = rho_c_per_m3.shape
    kz = np.fft.fftfreq(nz)
    ky = np.fft.rfftfreq(ny)
    lam_z = (4.0 / (dz * dz)) * np.sin(pi * kz) ** 2
    lam_y = (4.0 / (dy * dy)) * np.sin(pi * ky) ** 2
    denom = lam_z[:, None] + lam_y[None, :]
    rho_hat = np.fft.rfft2(rho_c_per_m3)
    phi_hat = np.zeros_like(rho_hat)
    mask = denom > 0.0
    phi_hat[mask] = rho_hat[mask] / (EPSILON_0_F_PER_M * denom[mask])
    return np.fft.irfft2(phi_hat, s=(nz, ny)).astype(np.float64)


def solve_poisson_dirichlet_z_periodic_y(
    rho_c_per_m3: np.ndarray, dz: float, dy: float, anode_v: float, cathode_v: float
) -> np.ndarray:
    """Exact 2D Poisson solve: Dirichlet in z (nodes 0..nz), periodic in y (0..ny-1).

    Uses 1D rFFT along periodic y to decouple into (ny//2 + 1) independent 1D
    tridiagonal systems along z, solved to machine precision with vectorized Thomas.
    """

    nz_nodes, ny = rho_c_per_m3.shape
    nz = nz_nodes - 1
    m_int = nz - 1  # interior axial nodes 1 .. nz-1
    ky = np.fft.rfftfreq(ny)
    lam_y = (4.0 / (dy * dy)) * np.sin(pi * ky) ** 2  # (n_modes,)
    n_modes = ky.size
    inv_dz2 = 1.0 / (dz * dz)

    rhs_hat = np.fft.rfft(rho_c_per_m3[1:nz, :], axis=1) / EPSILON_0_F_PER_M  # (m_int, n_modes)
    # Dirichlet boundary contributions enter only mode 0 (uniform in y): rfft(const) = ny * const
    rhs_hat[0, 0] += inv_dz2 * (ny * anode_v)
    rhs_hat[-1, 0] += inv_dz2 * (ny * cathode_v)

    # Vectorized Thomas algorithm across all Fourier modes simultaneously:
    # (-inv_dz2) phi_{k-1} + (2*inv_dz2 + lam_y) phi_k + (-inv_dz2) phi_{k+1} = rhs_k
    diag = (2.0 * inv_dz2 + lam_y).astype(np.complex128)  # (n_modes,)
    off = -inv_dz2
    c_prime = np.empty((m_int, n_modes), dtype=np.complex128)
    d_prime = np.empty((m_int, n_modes), dtype=np.complex128)

    c_prime[0] = off / diag
    d_prime[0] = rhs_hat[0] / diag
    for k in range(1, m_int):
        denom = diag - off * c_prime[k - 1]
        c_prime[k] = off / denom
        d_prime[k] = (rhs_hat[k] - off * d_prime[k - 1]) / denom

    sol_hat = np.empty((m_int, n_modes), dtype=np.complex128)
    sol_hat[-1] = d_prime[-1]
    for k in range(m_int - 2, -1, -1):
        sol_hat[k] = d_prime[k] - c_prime[k] * sol_hat[k + 1]

    phi = np.empty((nz_nodes, ny), dtype=np.float64)
    phi[0, :] = anode_v
    phi[-1, :] = cathode_v
    phi[1:nz, :] = np.fft.irfft(sol_hat, n=ny, axis=1)
    return phi


def _deposit_zy_cpu(
    z: np.ndarray, y: np.ndarray, alive: np.ndarray, dz: float, dy: float, nz: int, ny: int, periodic_z: bool, q_weight: float
) -> np.ndarray:
    nz_nodes = nz if periodic_z else nz + 1
    out = np.zeros((nz_nodes, ny), dtype=np.float64)
    m = alive != 0
    if not np.any(m):
        return out
    fz = z[m] / dz
    fy = y[m] / dy
    iz = np.floor(fz).astype(np.int64)
    iy = np.floor(fy).astype(np.int64)
    sz = fz - iz
    sy = fy - iy
    if periodic_z:
        iz0 = iz % nz
        iz1 = (iz0 + 1) % nz
    else:
        iz0 = np.clip(iz, 0, nz - 1)
        iz1 = iz0 + 1
    iy0 = iy % ny
    iy1 = (iy0 + 1) % ny
    np.add.at(out, (iz0, iy0), (1.0 - sz) * (1.0 - sy) * q_weight)
    np.add.at(out, (iz1, iy0), sz * (1.0 - sy) * q_weight)
    np.add.at(out, (iz0, iy1), (1.0 - sz) * sy * q_weight)
    np.add.at(out, (iz1, iy1), sz * sy * q_weight)
    return out


def _push_zy_cpu(
    z: np.ndarray, y: np.ndarray, vx: np.ndarray, vy: np.ndarray, vz: np.ndarray, alive: np.ndarray,
    phi: np.ndarray, bx_profile: np.ndarray, ez_ext: float, dz: float, dy: float, lz: float, ly: float,
    nz: int, ny: int, periodic_z: bool, qm: float, dt: float,
) -> None:
    idx = np.flatnonzero(alive != 0)
    if idx.size == 0:
        return
    zp = z[idx]
    yp = y[idx]
    fz = zp / dz
    fy = yp / dy
    iz = np.floor(fz).astype(np.int64)
    iy = np.floor(fy).astype(np.int64)
    sz = fz - iz
    sy = fy - iy
    if periodic_z:
        iz0 = iz % nz
        iz1 = (iz0 + 1) % nz
    else:
        iz0 = np.clip(iz, 0, nz - 1)
        iz1 = iz0 + 1
    iy0 = iy % ny
    iy1 = (iy0 + 1) % ny

    p00 = phi[iz0, iy0]
    p10 = phi[iz1, iy0]
    p01 = phi[iz0, iy1]
    p11 = phi[iz1, iy1]
    ez = ez_ext - ((1.0 - sy) * (p10 - p00) + sy * (p11 - p01)) / dz
    ey = -((1.0 - sz) * (p01 - p00) + sz * (p11 - p10)) / dy
    bx = (1.0 - sz) * bx_profile[iz0] + sz * bx_profile[iz1]

    hk = 0.5 * qm * dt
    vxm = vx[idx]
    vym = vy[idx] + hk * ey
    vzm = vz[idx] + hk * ez
    tx = hk * bx
    sx = 2.0 * tx / (1.0 + tx * tx)
    vyp = vym + vzm * tx
    vzp = vzm - vym * tx
    vy_plus = vym + vzp * sx
    vz_plus = vzm - vyp * sx
    vxn = vxm
    vyn = vy_plus + hk * ey
    vzn = vz_plus + hk * ez

    zn = zp + vzn * dt
    yn = (yp + vyn * dt) % ly
    if periodic_z:
        zn = zn % lz
        z[idx] = zn
        y[idx] = yn
        vx[idx] = vxn
        vy[idx] = vyn
        vz[idx] = vzn
    else:
        keep = (zn >= 0.0) & (zn < lz)
        dead_idx = idx[~keep]
        alive[dead_idx] = 0
        k_idx = idx[keep]
        z[k_idx] = zn[keep]
        y[k_idx] = yn[keep]
        vx[k_idx] = vxn[keep]
        vy[k_idx] = vyn[keep]
        vz[k_idx] = vzn[keep]


def ecdi_config_from_cft_field(
    field_map: MagneticFieldMap,
    *,
    r_sample_m: float,
    z_start_m: float | None = None,
    z_end_m: float | None = None,
    ly_m: float | None = None,
    nz: int = 64,
    ny: int = 128,
    dt_s: float = 5.0e-12,
    steps: int = 2000,
    initial_density_per_m3: float = 1.0e17,
    electron_temperature_ev: float = 8.0,
    applied_ez_v_per_m: float = 2.0e4,
    periodic_z: bool = True,
    particles_per_cell: int = 32,
    seed: int = 0,
) -> ECDIConfig:
    """Build an ``ECDIConfig`` directly from an axisymmetric CFT ``MagneticFieldMap``.

    Samples ``|B_r(r_sample_m, z)|`` across the requested axial interval (typically a
    cusp magnetic barrier or exit acceleration zone) so the (z, theta) solver computes
    the first-principles ECDI anomalous mobility for the exact CFT magnetic topology.
    """

    grid = field_map.grid
    z_all = grid.z_m
    z0 = float(grid.geometry.z_min_m) if z_start_m is None else float(z_start_m)
    z1 = float(grid.geometry.z_max_m) if z_end_m is None else float(z_end_m)
    if z1 <= z0:
        raise PIC2DValidationError("z_end_m must exceed z_start_m")
    i_r = int(np.clip(round(r_sample_m / grid.dr_m), 0, grid.radial_cells))
    b_r_line = np.abs(np.asarray(field_map.b_r_t[i_r, :], dtype=np.float64))
    n_nodes = nz if periodic_z else nz + 1
    z_pts = np.linspace(z0, z1, n_nodes, endpoint=(not periodic_z))
    b_prof = np.interp(z_pts, z_all, b_r_line)
    # In periodic-box mode use RMS |B_r| of the cusp region; in axial mode keep full profile
    b_arg: float | tuple[float, ...]
    if periodic_z:
        b_rms = float(np.sqrt(np.mean(b_prof**2)))
        b_arg = max(b_rms, 1.0e-4)
    else:
        b_arg = tuple(float(max(v, 1.0e-4)) for v in b_prof)
    circumference = 2.0 * pi * max(r_sample_m, 1.0e-4)
    return ECDIConfig(
        lz_m=z1 - z0,
        ly_m=circumference if ly_m is None else float(ly_m),
        nz=nz,
        ny=ny,
        dt_s=dt_s,
        steps=steps,
        initial_density_per_m3=initial_density_per_m3,
        electron_temperature_ev=electron_temperature_ev,
        b_r_t=b_arg,
        applied_ez_v_per_m=applied_ez_v_per_m,
        periodic_z=periodic_z,
        particles_per_cell=particles_per_cell,
        seed=seed,
    )


def run_ecdi_2d_theta(config: ECDIConfig, *, backend: Literal["auto", "cpu", "cuda"] = "auto") -> ECDIResult:
    """Run the 2D-3V (z, theta) ECDI kinetic solver and extract anomalous electron mobility."""

    import time

    t_start = time.perf_counter()
    use_cuda = False
    if backend == "cuda":
        if wp is None:
            raise PIC2DValidationError("NVIDIA Warp is unavailable for backend='cuda'")
        wp.init()
        if not wp.is_cuda_available():
            raise PIC2DValidationError("CUDA is unavailable for backend='cuda'")
        use_cuda = True
    elif backend == "auto" and wp is not None:
        try:
            wp.init()
            use_cuda = bool(wp.is_cuda_available())
        except (ImportError, RuntimeError, OSError):
            use_cuda = False

    nz, ny = config.nz, config.ny
    dz, dy = config.dz_m, config.dy_m
    lz, ly = config.lz_m, config.ly_m
    nz_nodes = config.nz_nodes
    cell_area = dz * dy
    n_part = nz * ny * config.particles_per_cell
    # Macro-weight per unit depth in x (particles per meter of radial depth)
    macro_weight = config.initial_density_per_m3 * lz * ly / n_part

    rng = np.random.default_rng(config.seed)
    # Stratified uniform loading in (z, y) to minimise initial electrostatic shot noise
    z0_e = rng.uniform(0.0, lz, size=n_part)
    y0_e = rng.uniform(0.0, ly, size=n_part)
    # Load ions at the EXACT same initial positions (quiet start: rho(t=0) == 0!)
    z0_i = z0_e.copy()
    y0_i = y0_e.copy()

    bx_profile = config.b_r_profile_t()
    b_mean = float(np.mean(np.abs(bx_profile)))
    v_th_e = sqrt(config.electron_temperature_ev * EV_J / ELECTRON_MASS_KG)
    v_th_i = sqrt(config.ion_temperature_ev * EV_J / config.ion_mass_kg) if config.ion_temperature_ev > 0.0 else 0.0

    # Initialize electrons with Maxwellian + initial E x B drift in y for periodic_z mode
    v_drift_0 = (config.applied_ez_v_per_m / b_mean) if (config.periodic_z and b_mean > 0.0) else 0.0
    vx_e = rng.normal(0.0, v_th_e, size=n_part)
    vy_e = rng.normal(v_drift_0, v_th_e, size=n_part)
    vz_e = rng.normal(0.0, v_th_e, size=n_part)
    vx_i = rng.normal(0.0, v_th_i, size=n_part) if v_th_i > 0.0 else np.zeros(n_part, dtype=np.float64)
    vy_i = rng.normal(0.0, v_th_i, size=n_part) if v_th_i > 0.0 else np.zeros(n_part, dtype=np.float64)
    vz_i = rng.normal(0.0, v_th_i, size=n_part) if v_th_i > 0.0 else np.zeros(n_part, dtype=np.float64)
    alive_e = np.ones(n_part, dtype=np.int32)
    alive_i = np.ones(n_part, dtype=np.int32)

    qm_e = -ELEMENTARY_CHARGE_C / ELECTRON_MASS_KG
    qm_i = ELEMENTARY_CHARGE_C / config.ion_mass_kg
    ez_ext_e = config.applied_ez_v_per_m if config.periodic_z else 0.0
    ez_ext_i = config.applied_ez_v_per_m if (config.periodic_z and config.ion_feels_external_ez) else 0.0

    # Node area weighting for Dirichlet z endpoints (half-cell area at z=0 and z=Lz)
    node_area = np.full((nz_nodes, ny), cell_area, dtype=np.float64)
    if not config.periodic_z:
        node_area[0, :] *= 0.5
        node_area[-1, :] *= 0.5

    if use_cuda:
        dev = wp.get_device("cuda:0")
        d_ze = wp.array(z0_e, dtype=wp.float64, device=dev)
        d_ye = wp.array(y0_e, dtype=wp.float64, device=dev)
        d_vxe = wp.array(vx_e, dtype=wp.float64, device=dev)
        d_vye = wp.array(vy_e, dtype=wp.float64, device=dev)
        d_vze = wp.array(vz_e, dtype=wp.float64, device=dev)
        d_ae = wp.array(alive_e, dtype=wp.int32, device=dev)
        d_zi = wp.array(z0_i, dtype=wp.float64, device=dev)
        d_yi = wp.array(y0_i, dtype=wp.float64, device=dev)
        d_vxi = wp.array(vx_i, dtype=wp.float64, device=dev)
        d_vyi = wp.array(vy_i, dtype=wp.float64, device=dev)
        d_vzi = wp.array(vz_i, dtype=wp.float64, device=dev)
        d_ai = wp.array(alive_i, dtype=wp.int32, device=dev)
        d_ne_grid = wp.zeros(nz_nodes * ny, dtype=wp.float64, device=dev)
        d_ni_grid = wp.zeros(nz_nodes * ny, dtype=wp.float64, device=dev)
        d_phi = wp.zeros(nz_nodes * ny, dtype=wp.float64, device=dev)
        d_bx = wp.array(bx_profile, dtype=wp.float64, device=dev)
    else:
        ze, ye = z0_e, y0_e
        zi, yi = z0_i, y0_i

    times: list[float] = []
    wave_energies: list[float] = []
    rms_eys: list[float] = []
    mean_vzs: list[float] = []
    mean_vys: list[float] = []
    friction_samples: list[np.ndarray] = []
    ne_bar_samples: list[np.ndarray] = []
    ey_spec_samples: list[np.ndarray] = []

    phi = np.zeros((nz_nodes, ny), dtype=np.float64)
    ey_grid = np.zeros((nz_nodes, ny), dtype=np.float64)
    ne_grid = np.zeros((nz_nodes, ny), dtype=np.float64)
    p_z_int = 1 if config.periodic_z else 0
    tail_start_step = int((1.0 - config.saturation_tail_fraction) * config.steps)

    for step in range(config.steps):
        if use_cuda:
            d_ne_grid.zero_()
            d_ni_grid.zero_()
            wp.launch(
                _deposit_zy_kernel, dim=n_part,
                inputs=[d_ze, d_ye, d_ae, n_part, dz, dy, nz, ny, p_z_int, macro_weight, d_ne_grid],
                device=dev,
            )
            wp.launch(
                _deposit_zy_kernel, dim=n_part,
                inputs=[d_zi, d_yi, d_ai, n_part, dz, dy, nz, ny, p_z_int, macro_weight, d_ni_grid],
                device=dev,
            )
            ne_grid = d_ne_grid.numpy().reshape(nz_nodes, ny) / node_area
            ni_grid = d_ni_grid.numpy().reshape(nz_nodes, ny) / node_area
        else:
            ne_grid = _deposit_zy_cpu(ze, ye, alive_e, dz, dy, nz, ny, config.periodic_z, macro_weight) / node_area
            ni_grid = _deposit_zy_cpu(zi, yi, alive_i, dz, dy, nz, ny, config.periodic_z, macro_weight) / node_area

        rho = ELEMENTARY_CHARGE_C * (ni_grid - ne_grid)
        if config.periodic_z:
            phi = solve_poisson_periodic_2d(rho, dz, dy)
        else:
            phi = solve_poisson_dirichlet_z_periodic_y(rho, dz, dy, config.anode_v, config.cathode_v)

        if use_cuda:
            wp.copy(d_phi, wp.array(np.ascontiguousarray(phi).ravel(), dtype=wp.float64, device=dev))
            wp.launch(
                _push_zy_kernel, dim=n_part,
                inputs=[d_ze, d_ye, d_vxe, d_vye, d_vze, d_ae, n_part, d_phi, d_bx, ez_ext_e,
                        dz, dy, lz, ly, nz, ny, p_z_int, qm_e, config.dt_s],
                device=dev,
            )
            wp.launch(
                _push_zy_kernel, dim=n_part,
                inputs=[d_zi, d_yi, d_vxi, d_vyi, d_vzi, d_ai, n_part, d_phi, d_bx, ez_ext_i,
                        dz, dy, lz, ly, nz, ny, p_z_int, qm_i, config.dt_s],
                device=dev,
            )
        else:
            _push_zy_cpu(
                ze, ye, vx_e, vy_e, vz_e, alive_e, phi, bx_profile, ez_ext_e,
                dz, dy, lz, ly, nz, ny, config.periodic_z, qm_e, config.dt_s,
            )
            _push_zy_cpu(
                zi, yi, vx_i, vy_i, vz_i, alive_i, phi, bx_profile, ez_ext_i,
                dz, dy, lz, ly, nz, ny, config.periodic_z, qm_i, config.dt_s,
            )

        # Optional weak isotropic elastic scattering on electrons
        if config.electron_neutral_nu_per_s > 0.0:
            p_coll = 1.0 - np.exp(-config.electron_neutral_nu_per_s * config.dt_s)
            if use_cuda:
                vx_e = d_vxe.numpy()
                vy_e = d_vye.numpy()
                vz_e = d_vze.numpy()
                alive_e = d_ae.numpy()
            hit = (alive_e != 0) & (rng.random(n_part) < p_coll)
            if np.any(hit):
                spd = np.sqrt(vx_e[hit] ** 2 + vy_e[hit] ** 2 + vz_e[hit] ** 2)
                cos_t = rng.uniform(-1.0, 1.0, size=spd.size)
                sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t * cos_t))
                ang = rng.uniform(0.0, 2.0 * pi, size=spd.size)
                vx_e[hit] = spd * sin_t * np.cos(ang)
                vy_e[hit] = spd * sin_t * np.sin(ang)
                vz_e[hit] = spd * cos_t
                if use_cuda:
                    wp.copy(d_vxe, wp.array(vx_e, dtype=wp.float64, device=dev))
                    wp.copy(d_vye, wp.array(vy_e, dtype=wp.float64, device=dev))
                    wp.copy(d_vze, wp.array(vz_e, dtype=wp.float64, device=dev))

        if (step + 1) % config.diagnostic_interval == 0 or step == config.steps - 1:
            # Periodic central difference for azimuthal electric field E_y = -d phi / dy
            ey_grid = -(np.roll(phi, -1, axis=1) - np.roll(phi, 1, axis=1)) / (2.0 * dy)
            ey_fluc = ey_grid - np.mean(ey_grid, axis=1, keepdims=True)
            ne_bar = np.mean(ne_grid, axis=1)
            ne_fluc = ne_grid - ne_bar[:, None]
            # Wave-particle instability friction force density R_{ey}(z) = -e <dn_e * dE_y>
            r_ey = -ELEMENTARY_CHARGE_C * np.mean(ne_fluc * ey_fluc, axis=1)

            if use_cuda:
                vye_cur = d_vye.numpy()
                vze_cur = d_vze.numpy()
                ae_cur = d_ae.numpy() != 0
            else:
                vye_cur = vy_e
                vze_cur = vz_e
                ae_cur = alive_e != 0

            mean_vy = float(np.mean(vye_cur[ae_cur])) if np.any(ae_cur) else 0.0
            mean_vz = float(np.mean(vze_cur[ae_cur])) if np.any(ae_cur) else 0.0
            w_ey = 0.5 * EPSILON_0_F_PER_M * float(np.sum(ey_fluc * ey_fluc)) * cell_area
            rms_ey = float(np.sqrt(np.mean(ey_fluc * ey_fluc)))

            times.append((step + 1) * config.dt_s)
            wave_energies.append(w_ey)
            rms_eys.append(rms_ey)
            mean_vzs.append(mean_vz)
            mean_vys.append(mean_vy)

            if step >= tail_start_step:
                friction_samples.append(r_ey)
                ne_bar_samples.append(ne_bar)
                ey_fft = np.fft.rfft(ey_fluc, axis=1) / ny
                ey_spec_samples.append(np.mean(np.abs(ey_fft) ** 2, axis=0))

    if use_cuda:
        wp.synchronize_device(dev)

    # Aggregate saturated-tail anomalous transport quantities
    r_ey_mean = np.mean(friction_samples, axis=0) if friction_samples else np.zeros(nz_nodes, dtype=np.float64)
    ne_bar_mean = np.mean(ne_bar_samples, axis=0) if ne_bar_samples else np.full(nz_nodes, config.initial_density_per_m3)
    tail_idx = max(0, len(mean_vys) - max(1, len(friction_samples)))
    vy_tail = float(np.mean(mean_vys[tail_idx:])) if mean_vys else 0.0
    vz_tail = float(np.mean(mean_vzs[tail_idx:])) if mean_vzs else 0.0

    # Effective anomalous collision frequency from wave-particle friction:
    # nu_an(z) = |R_{ey}(z)| / (m_e * n_e(z) * |v_{ey}|)
    omega_ce_prof = ELEMENTARY_CHARGE_C * np.maximum(np.abs(bx_profile), 1.0e-6) / ELECTRON_MASS_KG
    denom_mom = ELECTRON_MASS_KG * np.maximum(ne_bar_mean, 1.0) * max(abs(vy_tail), 1.0e3)
    nu_an_prof = np.abs(r_ey_mean) / denom_mom
    alpha_prof = nu_an_prof / omega_ce_prof
    alpha_friction_mean = float(np.mean(alpha_prof))
    # Independent cross-check from actual axial cross-field electron drift: |v_ez| / |v_ey|
    alpha_mobility_mean = float(abs(vz_tail) / max(abs(vy_tail), 1.0e3))

    ky_arr = 2.0 * pi * np.fft.rfftfreq(ny, d=dy)
    spec_mean = np.mean(ey_spec_samples, axis=0) if ey_spec_samples else np.zeros_like(ky_arr)
    if spec_mean.size > 1 and float(np.max(spec_mean[1:])) > 0.0:
        dom_idx = int(np.argmax(spec_mean[1:])) + 1
        dom_ky = float(ky_arr[dom_idx])
        dom_wl = float(2.0 * pi / dom_ky)
    else:
        dom_ky = 0.0
        dom_wl = float("inf")

    omega_ce_mean = ELEMENTARY_CHARGE_C * max(b_mean, 1.0e-6) / ELECTRON_MASS_KG
    v_eb = abs(config.applied_ez_v_per_m / max(b_mean, 1.0e-6)) if config.periodic_z else max(abs(vy_tail), 1.0e3)
    theo_ky = omega_ce_mean / max(v_eb, 1.0)

    z_m = np.arange(nz_nodes, dtype=np.float64) * dz
    wall_s = time.perf_counter() - t_start
    return ECDIResult(
        config=config,
        backend="warp-cuda" if use_cuda else "cpu",
        z_m=z_m,
        time_s=np.asarray(times, dtype=np.float64),
        wave_energy_ey_j_per_m=np.asarray(wave_energies, dtype=np.float64),
        rms_ey_v_per_m=np.asarray(rms_eys, dtype=np.float64),
        mean_vz_e_m_per_s=np.asarray(mean_vzs, dtype=np.float64),
        mean_vy_e_m_per_s=np.asarray(mean_vys, dtype=np.float64),
        friction_force_n_per_m3=r_ey_mean,
        nu_anomalous_profile_per_s=nu_an_prof,
        alpha_eff_profile=alpha_prof,
        alpha_eff_mean=alpha_friction_mean,
        alpha_mobility_mean=alpha_mobility_mean,
        ky_per_m=ky_arr,
        ey_power_spectrum=spec_mean,
        dominant_ky_per_m=dom_ky,
        dominant_wavelength_m=dom_wl,
        theoretical_ecdi_ky_per_m=theo_ky,
        final_phi_v=phi,
        final_ey_v_per_m=ey_grid,
        final_ne_per_m3=ne_grid,
        wall_s=wall_s,
    )


def scan_ecdi_axial_profile(
    field_map: MagneticFieldMap,
    *,
    z_windows_m: tuple[tuple[float, float], ...],
    r_sample_m: float,
    ez_profile_v_per_m: tuple[float, ...] | float = 3.5e4,
    density_profile_per_m3: tuple[float, ...] | float = 2.0e17,
    te_profile_ev: tuple[float, ...] | float = 6.0,
    ly_m: float = 5.0e-3,
    nz: int = 8,
    ny: int = 128,
    dt_s: float = 1.0e-11,
    steps: int = 12_000,
    particles_per_cell: int = 48,
    backend: Literal["auto", "cpu", "cuda"] = "auto",
    min_alpha: float = 1.0e-4,
    max_alpha: float = 0.5,
    model: str = ANOMALOUS_MODEL_ROTATION,
    seed: int = 0,
) -> tuple[list[ECDIResult], AnomalousCollisionConfig]:
    """Run sequential (z, theta) ECDI simulations across axial CFT stations and return
    both per-station results and a spatially-resolved ``AnomalousCollisionConfig(alpha_z_profile=...)``.
    """

    if len(z_windows_m) < 2:
        raise PIC2DValidationError("scan_ecdi_axial_profile requires at least 2 axial windows")
    n_win = len(z_windows_m)
    ez_list = (float(ez_profile_v_per_m),) * n_win if isinstance(ez_profile_v_per_m, (int, float)) else tuple(float(v) for v in ez_profile_v_per_m)
    ne_list = (float(density_profile_per_m3),) * n_win if isinstance(density_profile_per_m3, (int, float)) else tuple(float(v) for v in density_profile_per_m3)
    te_list = (float(te_profile_ev),) * n_win if isinstance(te_profile_ev, (int, float)) else tuple(float(v) for v in te_profile_ev)
    if not (len(ez_list) == len(ne_list) == len(te_list) == n_win):
        raise PIC2DValidationError("profile lengths must match z_windows_m")

    station_results: list[ECDIResult] = []
    knots: list[tuple[float, float]] = []
    for idx, ((z0, z1), ez_v, ne_v, te_v) in enumerate(zip(z_windows_m, ez_list, ne_list, te_list)):
        cfg = ecdi_config_from_cft_field(
            field_map,
            r_sample_m=r_sample_m,
            z_start_m=z0,
            z_end_m=z1,
            ly_m=ly_m,
            nz=nz,
            ny=ny,
            dt_s=dt_s,
            steps=steps,
            initial_density_per_m3=ne_v,
            electron_temperature_ev=te_v,
            applied_ez_v_per_m=ez_v,
            periodic_z=True,
            particles_per_cell=particles_per_cell,
            seed=seed + idx,
        )
        res = run_ecdi_2d_theta(cfg, backend=backend)
        station_results.append(res)
        alpha_val = float(np.clip(res.alpha_eff_mean, min_alpha, max_alpha))
        knots.append((0.5 * (z0 + z1), alpha_val))

    mean_alpha = float(np.clip(np.mean([a for _, a in knots]), min_alpha, max_alpha))
    an_cfg = AnomalousCollisionConfig(alpha=mean_alpha, model=model, alpha_z_profile=tuple(knots))
    return station_results, an_cfg


__all__ = [
    "ECDIConfig",
    "ECDIResult",
    "ecdi_config_from_cft_field",
    "run_ecdi_2d_theta",
    "scan_ecdi_axial_profile",
    "solve_poisson_dirichlet_z_periodic_y",
    "solve_poisson_periodic_2d",
]
