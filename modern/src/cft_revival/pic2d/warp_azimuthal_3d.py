"""GPU-accelerated 3D3V Spectral-Azimuthal Fourier-Mode Cylindrical PIC Engine (T3.4).

Implements a self-consistent 3D3V cylindrical ``(r, theta, z, vr, vt, vz)`` PIC
engine using continuous azimuthal Fourier harmonics ``m = 0 .. M_max`` directly
on NVIDIA Warp (CUDA GPU with identical Warp CPU fallback):

* **Spectral-Azimuthal Charge Deposition (GPU Warp kernel)**:
  Deposits every macro-particle directly into modal charge arrays
  ``rho_cos[m, ir, iz]``, ``rho_sin[m, ir, iz]`` for ``m = 0 .. M_max`` using
  CIC (order 1) or TSC (order 2) ``(r, z)`` shape weights multiplied by
  ``cos(m_eff * theta)`` / ``sin(m_eff * theta)`` computed via the two-term
  register Chebyshev recurrence:

  .. math::

      c_m = 2 c_1 c_{m-1} - c_{m-2}, \\qquad s_m = 2 c_1 s_{m-1} - s_{m-2},

  requiring **zero** ``sin``/``cos`` calls for ``m >= 2``.

* **Per-Mode Cylindrical Poisson Solve**:
  Solves the decoupled cylindrical Helmholtz system for each mode ``m = 0 .. M_max``:

  .. math::

      -\\frac{1}{r}\\frac{\\partial}{\\partial r}\\left(r \\frac{\\partial \\phi_m}{\\partial r}\\right)
      - \\frac{\\partial^2 \\phi_m}{\\partial z^2}
      + \\frac{m_{\\mathrm{eff}}^2}{r^2} \\phi_m = \\frac{\\rho_m}{\\varepsilon_0},

  enforcing exact cylindrical axis regularity (``phi_m(0, z) = 0`` for ``m >= 1``,
  ``dphi_0/dr(0, z) = 0``), with both a 100% on-GPU CUDA-graph-capturable batched
  Jacobi-PCG solver (``poisson_solver="gpu_pcg"``) and an exact SuperLU direct
  modal bridge via :class:`~cft_revival.pic2d.azimuthal_3d.AzimuthalPoisson3D`
  (``poisson_solver="direct"``).

* **3D Spectral-Azimuthal Electric Field Gather (GPU Warp kernel)**:
  Evaluates exact ``(E_r, E_theta, E_z)`` at every particle's ``(r, theta, z)``
  directly from modal potentials/fields using the same register Chebyshev
  recurrence, including exact singularity-free:

  .. math::

      E_\\theta(r, \\theta, z) = -\\frac{1}{r}\\frac{\\partial \\phi}{\\partial \\theta}
      = \\frac{1}{r}\\sum_{m=1}^{M_{\\max}} m_{\\mathrm{eff}}
        \\left[\\phi_{\\cos,m}(r, z) \\sin(m_{\\mathrm{eff}}\\theta)
        - \\phi_{\\sin,m}(r, z) \\cos(m_{\\mathrm{eff}}\\theta)\\right].

* **Exact 3D Cylindrical Boris Pusher + Azimuthal Advance (GPU Warp kernel)**:
  Advances ``(r, theta, z, vr, vt, vz)`` via Cartesian-rotational Boris update
  (singularity-free as ``r -> 0``, conserving canonical angular momentum
  ``P_theta`` to machine precision when ``E_theta = 0``), with optional GPU
  electron-neutral MCC scattering and dielectric wall surface charging.

* **First-Principles Azimuthal Transport Diagnostics (Zero Prescribed Alpha)**:
  Computes live modal power spectrum ``P_m(t)``, Parseval electrostatic energies
  ``W_m(t)``, rotating spoke frequency ``f_spoke``, azimuthal electric field RMS
  ``E_theta_rms``, fluctuation correlation ``<delta n_e * delta E_theta>``, and
  emergent effective cross-field mobility / Bohm parameter ``alpha_eff(r, z)``
  directly from first principles with zero tunable alpha closure.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, pi, sqrt
from numbers import Real
from typing import Any, Literal

import numpy as np

from .azimuthal_3d import (
    AzimuthalModeConfig,
    AzimuthalPoisson3D,
    _mode_mass_array,
    _permittivity_weighted_volume,
)
from .bspline_tsc import build_plasma_fold_map
from .mesh import MeshMasks
from .models import (
    ELEMENTARY_CHARGE_C,
    EV_J,
    LIGHT_SPEED_M_PER_S,
    BoundaryPotentials,
    Grid2D,
    ParticleArrays,
    PIC2DConvergenceError,
    PIC2DDeviceError,
    PIC2DValidationError,
    electron_species,
    xenon_ion_species,
)
from .poisson import boundary_potential_array

try:
    import warp as wp
except (ImportError, RuntimeError):  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]


_TWO_PI = 2.0 * pi
_INV_C2 = 1.0 / (LIGHT_SPEED_M_PER_S**2)


def _finite_real(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise PIC2DValidationError(f"{name} must be a real scalar, not {type(value).__name__}")
    out = float(value)
    if not isfinite(out):
        raise PIC2DValidationError(f"{name} must be finite")
    return out


def _positive_real(name: str, value: object) -> float:
    out = _finite_real(name, value)
    if out <= 0.0:
        raise PIC2DValidationError(f"{name} must be positive")
    return out


def _int_min(name: str, value: object, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise PIC2DValidationError(f"{name} must be an integer")
    out = int(value)
    if out < minimum:
        raise PIC2DValidationError(f"{name} must be >= {minimum}")
    return out


def _resolve_device(device: str | Any) -> Any:
    if wp is None:
        raise PIC2DDeviceError("NVIDIA Warp is required for WarpAzimuthal3DEngine")
    wp.init()
    if not isinstance(device, str):
        return device
    req = device.strip().lower()
    if req == "auto":
        return wp.get_device("cuda:0") if wp.is_cuda_available() else wp.get_device("cpu")
    if req == "cuda":
        req = "cuda:0"
    try:
        return wp.get_device(req)
    except (RuntimeError, ValueError) as exc:
        raise PIC2DDeviceError(f"Warp device {device!r} is unavailable") from exc


def canonical_angular_momentum(
    r_m: np.ndarray,
    vt_m_per_s: np.ndarray,
    b_z_t: np.ndarray | float,
    charge_c: float,
    mass_kg: float,
    *,
    vr_m_per_s: np.ndarray | None = None,
    vz_m_per_s: np.ndarray | None = None,
    dt_s: float = 0.0,
    relativistic: bool = True,
) -> np.ndarray:
    """Compute canonical angular momentum ``P_theta = gamma * m * r * v_theta + q * psi``.

    For a uniform axial magnetic field ``B_z`` with flux function ``psi(r) = 0.5 * B_z * r^2``,
    the leapfrog Boris integrator exactly preserves the discrete symplectic invariant
    (Qin et al., Phys. Plasmas 20, 084503, 2013):

    .. math::

        P_\\theta^{\\mathrm{symp}} = \\gamma m r^{n+1} v_\\theta^{n+1/2}
        + \\frac{1}{2} q B_z \\left(\\mathbf{x}^{n+1} \\cdot \\mathbf{x}^n\\right),

    where :math:`\\mathbf{x}^{n+1} \\cdot \\mathbf{x}^n = r^{n+1}(r^{n+1} - v_r^{n+1/2} \\Delta t)`.
    Passing ``dt_s = 0.0`` (or ``vr_m_per_s = None``) evaluates the synchronous
    continuous expression ``gamma * m * r * v_theta + 0.5 * q * B_z * r^2``.
    """

    r = np.asarray(r_m, dtype=np.float64)
    vt = np.asarray(vt_m_per_s, dtype=np.float64)
    bz = np.asarray(b_z_t, dtype=np.float64)
    vr = np.zeros_like(r) if vr_m_per_s is None else np.asarray(vr_m_per_s, dtype=np.float64)
    vz = np.zeros_like(r) if vz_m_per_s is None else np.asarray(vz_m_per_s, dtype=np.float64)

    if relativistic:
        speed2 = vr * vr + vt * vt + vz * vz
        gamma = 1.0 / np.sqrt(1.0 - speed2 * _INV_C2)
    else:
        gamma = np.ones_like(r)

    if dt_s != 0.0 and vr_m_per_s is not None:
        psi = 0.5 * bz * r * (r - vr * float(dt_s))
    else:
        psi = 0.5 * bz * (r * r)
    return gamma * float(mass_kg) * r * vt + float(charge_c) * psi


@dataclass(frozen=True, slots=True)
class WarpAzimuthal3DConfig:
    """Configuration for :class:`WarpAzimuthal3DEngine`."""

    max_mode: int = 4
    sector_fraction: float = 1.0
    shape_order: Literal[1, 2] = 1
    field_gather: Literal["nodal", "energy_conserving"] = "nodal"
    poisson_solver: Literal["auto", "direct", "gpu_pcg"] = "auto"
    poisson_relative_tolerance: float = 1.0e-12
    pcg_max_iters: int = 0
    use_cuda_graph: bool = False
    dt_s: float = 1.0e-12
    macro_weight: float = 1.0e5
    ion_subcycle: int = 1
    relativistic: bool = True
    boundary_mode: Literal["absorbing", "reflecting"] = "absorbing"
    dielectric_wall_charging: bool = False
    cathode_replenish: bool = False
    replenish_te_ev: float = 5.0
    replenish_ti_ev: float = 0.5
    ionization_z_frac_min: float = 0.15
    ionization_z_frac_max: float = 0.45
    mcc_collision_freq_hz: float = 0.0
    seed: int = 42

    def __post_init__(self) -> None:
        max_mode = _int_min("max_mode", self.max_mode, 0)
        sector = _finite_real("sector_fraction", self.sector_fraction)
        if not (0.0 < sector <= 1.0):
            raise PIC2DValidationError("sector_fraction must lie in (0, 1]")
        if self.shape_order not in (1, 2):
            raise PIC2DValidationError("shape_order must be 1 (CIC) or 2 (TSC)")
        if self.field_gather not in ("nodal", "energy_conserving"):
            raise PIC2DValidationError("field_gather must be 'nodal' or 'energy_conserving'")
        if self.poisson_solver not in ("auto", "direct", "gpu_pcg"):
            raise PIC2DValidationError("poisson_solver must be 'auto', 'direct', or 'gpu_pcg'")
        rel_tol = _positive_real("poisson_relative_tolerance", self.poisson_relative_tolerance)
        pcg_iters = _int_min("pcg_max_iters", self.pcg_max_iters, 0)
        dt = _positive_real("dt_s", self.dt_s)
        w = _positive_real("macro_weight", self.macro_weight)
        sub = _int_min("ion_subcycle", self.ion_subcycle, 1)
        if self.boundary_mode not in ("absorbing", "reflecting"):
            raise PIC2DValidationError("boundary_mode must be 'absorbing' or 'reflecting'")
        rep_te = _positive_real("replenish_te_ev", self.replenish_te_ev)
        rep_ti = _positive_real("replenish_ti_ev", self.replenish_ti_ev)
        iz_min = _finite_real("ionization_z_frac_min", self.ionization_z_frac_min)
        iz_max = _finite_real("ionization_z_frac_max", self.ionization_z_frac_max)
        if not (0.0 <= iz_min < iz_max <= 1.0):
            raise PIC2DValidationError("ionization_z_frac_min/max must satisfy 0 <= min < max <= 1")
        mcc_nu = _finite_real("mcc_collision_freq_hz", self.mcc_collision_freq_hz)
        if mcc_nu < 0.0:
            raise PIC2DValidationError("mcc_collision_freq_hz must be non-negative")
        seed = _int_min("seed", self.seed, 0)

        object.__setattr__(self, "max_mode", max_mode)
        object.__setattr__(self, "sector_fraction", sector)
        object.__setattr__(self, "poisson_relative_tolerance", rel_tol)
        object.__setattr__(self, "pcg_max_iters", pcg_iters)
        object.__setattr__(self, "dt_s", dt)
        object.__setattr__(self, "macro_weight", w)
        object.__setattr__(self, "ion_subcycle", sub)
        object.__setattr__(self, "cathode_replenish", bool(self.cathode_replenish))
        object.__setattr__(self, "replenish_te_ev", rep_te)
        object.__setattr__(self, "replenish_ti_ev", rep_ti)
        object.__setattr__(self, "ionization_z_frac_min", iz_min)
        object.__setattr__(self, "ionization_z_frac_max", iz_max)
        object.__setattr__(self, "mcc_collision_freq_hz", mcc_nu)
        object.__setattr__(self, "seed", seed)


@dataclass(frozen=True, slots=True)
class AzimuthalTransportDiagnostics:
    """First-principles self-consistent azimuthal spoke & cross-field transport diagnostics."""

    mode_power_l2: np.ndarray
    mode_energies_j: np.ndarray
    dominant_spoke_mode: int
    spoke_energy_fraction: float
    spoke_freq_hz: float
    mode_freq_hz: np.ndarray
    e_theta_rms_v_per_m: float
    e_theta_max_v_per_m: float
    ne_et_corr_2d: np.ndarray
    alpha_eff_2d: np.ndarray
    alpha_eff_mean: float
    mu_perp_eff_2d: np.ndarray
    hall_param_eff: float


@dataclass(frozen=True, slots=True)
class WarpAzimuthal3DStepResult:
    """Per-step fields, counts, and azimuthal transport diagnostics from :class:`WarpAzimuthal3DEngine`."""

    step: int
    time_s: float
    phi_cos: np.ndarray
    phi_sin: np.ndarray
    e_r_cos: np.ndarray
    e_r_sin: np.ndarray
    e_theta_cos: np.ndarray
    e_theta_sin: np.ndarray
    e_z_cos: np.ndarray
    e_z_sin: np.ndarray
    diagnostics: AzimuthalTransportDiagnostics | None
    electron_count: int
    ion_count: int
    absorbed_electrons: dict[str, int]
    absorbed_ions: dict[str, int]
    max_mode_residual_l2: float


# ---------------------------------------------------------------------------
# NVIDIA Warp GPU / CPU Kernels
# ---------------------------------------------------------------------------

if wp is not None:
    F64 = wp.float64

    @wp.kernel
    def _zero_f64_kernel(arr: wp.array(dtype=F64), n: int):
        idx = wp.tid()
        if idx < n:
            arr[idx] = F64(0.0)

    @wp.kernel
    def _zero_i32_kernel(arr: wp.array(dtype=wp.int32), n: int):
        idx = wp.tid()
        if idx < n:
            arr[idx] = 0

    @wp.kernel
    def _increment_seed_kernel(seed_arr: wp.array(dtype=wp.int32)):
        if wp.tid() == 0:
            seed_arr[0] = (seed_arr[0] * 1664525 + 1013904223) & 0x7FFFFFFF

    # -------------------------------------------------- Spectral Charge Deposit

    @wp.kernel
    def deposit_spectral_cic_kernel(
        r: wp.array(dtype=F64),
        theta: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        vt: wp.array(dtype=F64),
        w: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        n_part: int,
        q_macro: F64,
        dr: F64,
        dz: F64,
        z_min: F64,
        nr: int,
        nz: int,
        max_mode: int,
        inv_sector: F64,
        deposit_vt: int,
        q_cos: wp.array(dtype=F64),
        q_sin: wp.array(dtype=F64),
        vt_moment: wp.array(dtype=F64),
    ):
        """Spectral-azimuthal CIC charge deposition using register Chebyshev recurrence."""

        p = wp.tid()
        if p >= n_part or alive[p] == 0:
            return

        wp_val = w[p]
        qp = q_macro * wp_val
        fr = r[p] / dr
        fz = (z[p] - z_min) / dz
        i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
        j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        s = wp.clamp(fr - F64(i), F64(0.0), F64(1.0))
        t = wp.clamp(fz - F64(j), F64(0.0), F64(1.0))

        om_s = F64(1.0) - s
        om_t = F64(1.0) - t
        b00 = om_s * om_t
        b10 = s * om_t
        b01 = om_s * t
        b11 = s * t

        w00 = b00 * qp
        w10 = b10 * qp
        w01 = b01 * qp
        w11 = b11 * qp

        stride = nz + 1
        n_nodes = (nr + 1) * stride
        base = i * stride + j

        # Mode m = 0 (azimuthal DC, factor 1.0)
        wp.atomic_add(q_cos, base, w00)
        wp.atomic_add(q_cos, base + stride, w10)
        wp.atomic_add(q_cos, base + 1, w01)
        wp.atomic_add(q_cos, base + stride + 1, w11)

        if deposit_vt != 0:
            vtw = vt[p] * wp_val
            wp.atomic_add(vt_moment, base, b00 * vtw)
            wp.atomic_add(vt_moment, base + stride, b10 * vtw)
            wp.atomic_add(vt_moment, base + 1, b01 * vtw)
            wp.atomic_add(vt_moment, base + stride + 1, b11 * vtw)

        # Modes m = 1 .. max_mode via exact Chebyshev recurrence (ZERO sin/cos for m >= 2)
        if max_mode >= 1:
            th = theta[p] * inv_sector
            c1 = wp.cos(th)
            s1 = wp.sin(th)
            two_c1 = F64(2.0) * c1
            c_prev = F64(1.0)
            s_prev = F64(0.0)
            c_curr = c1
            s_curr = s1
            for m in range(1, max_mode + 1):
                off = m * n_nodes + base
                fc = F64(2.0) * c_curr
                fs = F64(2.0) * s_curr
                wp.atomic_add(q_cos, off, w00 * fc)
                wp.atomic_add(q_cos, off + stride, w10 * fc)
                wp.atomic_add(q_cos, off + 1, w01 * fc)
                wp.atomic_add(q_cos, off + stride + 1, w11 * fc)
                wp.atomic_add(q_sin, off, w00 * fs)
                wp.atomic_add(q_sin, off + stride, w10 * fs)
                wp.atomic_add(q_sin, off + 1, w01 * fs)
                wp.atomic_add(q_sin, off + stride + 1, w11 * fs)

                c_next = two_c1 * c_curr - c_prev
                s_next = two_c1 * s_curr - s_prev
                c_prev = c_curr
                s_prev = s_curr
                c_curr = c_next
                s_curr = s_next

    @wp.kernel
    def deposit_spectral_tsc_kernel(
        r: wp.array(dtype=F64),
        theta: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        vt: wp.array(dtype=F64),
        w: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        n_part: int,
        q_macro: F64,
        dr: F64,
        dz: F64,
        z_min: F64,
        nr: int,
        nz: int,
        max_mode: int,
        inv_sector: F64,
        deposit_vt: int,
        fold_map: wp.array(dtype=wp.int32),
        q_cos: wp.array(dtype=F64),
        q_sin: wp.array(dtype=F64),
        vt_moment: wp.array(dtype=F64),
    ):
        """Spectral-azimuthal 2nd-order TSC (quadratic B-spline) charge deposition."""

        p = wp.tid()
        if p >= n_part or alive[p] == 0:
            return

        wp_val = w[p]
        qp = q_macro * wp_val
        stride = nz + 1
        n_r_nodes = nr + 1
        n_z_nodes = nz + 1
        n_nodes = n_r_nodes * n_z_nodes

        ur = wp.clamp(r[p] / dr, F64(0.0), F64(nr))
        uz = wp.clamp((z[p] - z_min) / dz, F64(0.0), F64(nz))
        kr = wp.clamp(int(wp.floor(ur + F64(0.5))), 0, nr)
        kz = wp.clamp(int(wp.floor(uz + F64(0.5))), 0, nz)
        dr_off = ur - F64(kr)
        dz_off = uz - F64(kz)

        hrm = F64(0.5) - dr_off
        hrp = F64(0.5) + dr_off
        wr0 = F64(0.5) * hrm * hrm
        wr1 = F64(0.75) - dr_off * dr_off
        wr2 = F64(0.5) * hrp * hrp

        hzm = F64(0.5) - dz_off
        hzp = F64(0.5) + dz_off
        wz0 = F64(0.5) * hzm * hzm
        wz1 = F64(0.75) - dz_off * dz_off
        wz2 = F64(0.5) * hzp * hzp

        ir_m1_raw = kr - 1
        ir_reflected = 1 if ir_m1_raw < 0 else 0
        ir0 = 1 if ir_m1_raw < 0 else ir_m1_raw
        ir1 = kr
        ir2 = kr + 1 if kr + 1 < n_r_nodes else nr

        iz0 = kz - 1 if kz > 0 else 0
        iz1 = kz
        iz2 = kz + 1 if kz + 1 < n_z_nodes else nz

        # Pre-fold the 9 stencil target indices
        n00 = fold_map[ir0 * stride + iz0]
        n01 = fold_map[ir0 * stride + iz1]
        n02 = fold_map[ir0 * stride + iz2]
        n10 = fold_map[ir1 * stride + iz0]
        n11 = fold_map[ir1 * stride + iz1]
        n12 = fold_map[ir1 * stride + iz2]
        n20 = fold_map[ir2 * stride + iz0]
        n21 = fold_map[ir2 * stride + iz1]
        n22 = fold_map[ir2 * stride + iz2]

        s00 = wr0 * wz0
        s01 = wr0 * wz1
        s02 = wr0 * wz2
        s10 = wr1 * wz0
        s11 = wr1 * wz1
        s12 = wr1 * wz2
        s20 = wr2 * wz0
        s21 = wr2 * wz1
        s22 = wr2 * wz2

        # m = 0 (even parity across r = 0)
        wp.atomic_add(q_cos, n00, s00 * qp)
        wp.atomic_add(q_cos, n01, s01 * qp)
        wp.atomic_add(q_cos, n02, s02 * qp)
        wp.atomic_add(q_cos, n10, s10 * qp)
        wp.atomic_add(q_cos, n11, s11 * qp)
        wp.atomic_add(q_cos, n12, s12 * qp)
        wp.atomic_add(q_cos, n20, s20 * qp)
        wp.atomic_add(q_cos, n21, s21 * qp)
        wp.atomic_add(q_cos, n22, s22 * qp)

        if deposit_vt != 0:
            vtw = vt[p] * wp_val
            wp.atomic_add(vt_moment, n00, s00 * vtw)
            wp.atomic_add(vt_moment, n01, s01 * vtw)
            wp.atomic_add(vt_moment, n02, s02 * vtw)
            wp.atomic_add(vt_moment, n10, s10 * vtw)
            wp.atomic_add(vt_moment, n11, s11 * vtw)
            wp.atomic_add(vt_moment, n12, s12 * vtw)
            wp.atomic_add(vt_moment, n20, s20 * vtw)
            wp.atomic_add(vt_moment, n21, s21 * vtw)
            wp.atomic_add(vt_moment, n22, s22 * vtw)

        if max_mode >= 1:
            th = theta[p] * inv_sector
            c1 = wp.cos(th)
            s1 = wp.sin(th)
            two_c1 = F64(2.0) * c1
            c_prev = F64(1.0)
            s_prev = F64(0.0)
            c_curr = c1
            s_curr = s1
            for m in range(1, max_mode + 1):
                off = m * n_nodes
                # Exact cylindrical axis parity (-1)^m on reflected ghost i = -1 -> i = +1
                p0 = F64(-1.0) if (ir_reflected != 0 and (m % 2) == 1) else F64(1.0)
                fc = F64(2.0) * qp * c_curr
                fs = F64(2.0) * qp * s_curr
                wp.atomic_add(q_cos, off + n00, p0 * s00 * fc)
                wp.atomic_add(q_cos, off + n01, p0 * s01 * fc)
                wp.atomic_add(q_cos, off + n02, p0 * s02 * fc)
                wp.atomic_add(q_cos, off + n10, s10 * fc)
                wp.atomic_add(q_cos, off + n11, s11 * fc)
                wp.atomic_add(q_cos, off + n12, s12 * fc)
                wp.atomic_add(q_cos, off + n20, s20 * fc)
                wp.atomic_add(q_cos, off + n21, s21 * fc)
                wp.atomic_add(q_cos, off + n22, s22 * fc)

                wp.atomic_add(q_sin, off + n00, p0 * s00 * fs)
                wp.atomic_add(q_sin, off + n01, p0 * s01 * fs)
                wp.atomic_add(q_sin, off + n02, p0 * s02 * fs)
                wp.atomic_add(q_sin, off + n10, s10 * fs)
                wp.atomic_add(q_sin, off + n11, s11 * fs)
                wp.atomic_add(q_sin, off + n12, s12 * fs)
                wp.atomic_add(q_sin, off + n20, s20 * fs)
                wp.atomic_add(q_sin, off + n21, s21 * fs)
                wp.atomic_add(q_sin, off + n22, s22 * fs)

                c_next = two_c1 * c_curr - c_prev
                s_next = two_c1 * s_curr - s_prev
                c_prev = c_curr
                s_prev = s_curr
                c_curr = c_next
                s_curr = s_next

    @wp.kernel
    def charge_to_rho_modal_kernel(
        q_e_cos: wp.array(dtype=F64),
        q_e_sin: wp.array(dtype=F64),
        q_i_cos: wp.array(dtype=F64),
        q_i_sin: wp.array(dtype=F64),
        inv_sector_shape_vol: wp.array(dtype=F64),
        n_modes: int,
        n_nodes: int,
        rho_cos: wp.array(dtype=F64),
        rho_sin: wp.array(dtype=F64),
        rho_e_cos: wp.array(dtype=F64),
        rho_e_sin: wp.array(dtype=F64),
    ):
        """Convert deposited modal charges (C) into modal volume charge densities (C/m^3)."""

        tid = wp.tid()
        total = n_modes * n_nodes
        if tid >= total:
            return
        m = tid // n_nodes
        n = tid - m * n_nodes
        inv_v = inv_sector_shape_vol[n]
        qe_c = q_e_cos[tid] * inv_v
        qi_c = q_i_cos[tid] * inv_v
        rho_e_cos[tid] = qe_c
        rho_cos[tid] = qe_c + qi_c
        if m == 0:
            rho_e_sin[tid] = F64(0.0)
            rho_sin[tid] = F64(0.0)
        else:
            qe_s = q_e_sin[tid] * inv_v
            qi_s = q_i_sin[tid] * inv_v
            rho_e_sin[tid] = qe_s
            rho_sin[tid] = qe_s + qi_s

    # -------------------------------------------------- GPU Batched Modal PCG

    @wp.func
    def _apply_mode_matvec_at(
        c: int,
        m: int,
        n: int,
        nr: int,
        nz: int,
        n_nodes: int,
        u: wp.array(dtype=F64),
        diag: wp.array(dtype=F64),
        mass: wp.array(dtype=F64),
        cond_r: wp.array(dtype=F64),
        cond_z: wp.array(dtype=F64),
    ) -> F64:
        """Evaluate ``(A_m u)[n]`` for component ``c`` (mode ``m``) on the 5-point cylindrical FV stencil."""

        stride = nz + 1
        i = n // stride
        j = n - i * stride
        base = c * n_nodes
        acc = (diag[n] + mass[m * n_nodes + n]) * u[base + n]
        if i < nr:
            acc = acc - cond_r[i * stride + j] * u[base + n + stride]
        if i > 0:
            acc = acc - cond_r[(i - 1) * stride + j] * u[base + n - stride]
        if j < nz:
            acc = acc - cond_z[i * nz + j] * u[base + n + 1]
        if j > 0:
            acc = acc - cond_z[i * nz + (j - 1)] * u[base + n - 1]
        return acc

    @wp.kernel
    def modal_pcg_init_scalars_kernel(
        rz: wp.array(dtype=F64),
        rz_new: wp.array(dtype=F64),
        pAp: wp.array(dtype=F64),
        rhs_norm2: wp.array(dtype=F64),
        res_norm2: wp.array(dtype=F64),
        alpha: wp.array(dtype=F64),
        beta: wp.array(dtype=F64),
        n_comp: int,
    ):
        c = wp.tid()
        if c >= n_comp:
            return
        rz[c] = F64(0.0)
        rz_new[c] = F64(0.0)
        pAp[c] = F64(0.0)
        rhs_norm2[c] = F64(0.0)
        res_norm2[c] = F64(0.0)
        alpha[c] = F64(0.0)
        beta[c] = F64(0.0)

    @wp.kernel
    def modal_pcg_assemble_rhs_kernel(
        rho_cos: wp.array(dtype=F64),
        rho_sin: wp.array(dtype=F64),
        surf_q_cos: wp.array(dtype=F64),
        surf_q_sin: wp.array(dtype=F64),
        bc_comp: wp.array(dtype=F64),
        plasma_geom_vol: wp.array(dtype=F64),
        diag: wp.array(dtype=F64),
        mass: wp.array(dtype=F64),
        inv_diag: wp.array(dtype=F64),
        cond_r: wp.array(dtype=F64),
        cond_z: wp.array(dtype=F64),
        unknown_mask: wp.array(dtype=wp.int32),
        nr: int,
        nz: int,
        n_nodes: int,
        n_comp: int,
        inv_sector: F64,
        rhs: wp.array(dtype=F64),
        x: wp.array(dtype=F64),
        r_vec: wp.array(dtype=F64),
        z_vec: wp.array(dtype=F64),
        p_vec: wp.array(dtype=F64),
        rz: wp.array(dtype=F64),
        rhs_norm2: wp.array(dtype=F64),
    ):
        """Assemble decoupled modal RHS ``b_c = V_geom * rho_c + Q_surf_c - A_m bc_c`` and initialize PCG."""

        tid = wp.tid()
        if tid >= n_comp * n_nodes:
            return
        c = tid // n_nodes
        n = tid - c * n_nodes
        m = 0 if c == 0 else (c + 1) // 2
        is_sin = 0 if c == 0 else (1 - (c % 2))

        if unknown_mask[m * n_nodes + n] == 0:
            rhs[tid] = F64(0.0)
            x[tid] = F64(0.0)
            r_vec[tid] = F64(0.0)
            z_vec[tid] = F64(0.0)
            p_vec[tid] = F64(0.0)
            return

        m_idx = m * n_nodes + n
        if is_sin == 0:
            src = rho_cos[m_idx] * plasma_geom_vol[n] + surf_q_cos[m_idx] * inv_sector
        else:
            src = rho_sin[m_idx] * plasma_geom_vol[n] + surf_q_sin[m_idx] * inv_sector

        a_bc = _apply_mode_matvec_at(c, m, n, nr, nz, n_nodes, bc_comp, diag, mass, cond_r, cond_z)
        b_val = src - a_bc
        z_val = inv_diag[m_idx] * b_val

        rhs[tid] = b_val
        x[tid] = F64(0.0)
        r_vec[tid] = b_val
        z_vec[tid] = z_val
        p_vec[tid] = z_val

        wp.atomic_add(rz, c, b_val * z_val)
        wp.atomic_add(rhs_norm2, c, b_val * b_val)

    @wp.kernel
    def modal_pcg_matvec_dot_kernel(
        p_vec: wp.array(dtype=F64),
        diag: wp.array(dtype=F64),
        mass: wp.array(dtype=F64),
        cond_r: wp.array(dtype=F64),
        cond_z: wp.array(dtype=F64),
        unknown_mask: wp.array(dtype=wp.int32),
        nr: int,
        nz: int,
        n_nodes: int,
        n_comp: int,
        Ap_vec: wp.array(dtype=F64),
        pAp: wp.array(dtype=F64),
    ):
        tid = wp.tid()
        if tid >= n_comp * n_nodes:
            return
        c = tid // n_nodes
        n = tid - c * n_nodes
        m = 0 if c == 0 else (c + 1) // 2
        if unknown_mask[m * n_nodes + n] == 0:
            Ap_vec[tid] = F64(0.0)
            return
        ap_val = _apply_mode_matvec_at(c, m, n, nr, nz, n_nodes, p_vec, diag, mass, cond_r, cond_z)
        Ap_vec[tid] = ap_val
        wp.atomic_add(pAp, c, p_vec[tid] * ap_val)

    @wp.kernel
    def modal_pcg_alpha_kernel(
        rz: wp.array(dtype=F64),
        pAp: wp.array(dtype=F64),
        n_comp: int,
        alpha: wp.array(dtype=F64),
        rz_new: wp.array(dtype=F64),
    ):
        c = wp.tid()
        if c >= n_comp:
            return
        denom = pAp[c]
        if denom > F64(1.0e-300):
            alpha[c] = rz[c] / denom
        else:
            alpha[c] = F64(0.0)
        pAp[c] = F64(0.0)
        rz_new[c] = F64(0.0)

    @wp.kernel
    def modal_pcg_update_kernel(
        alpha: wp.array(dtype=F64),
        p_vec: wp.array(dtype=F64),
        Ap_vec: wp.array(dtype=F64),
        inv_diag: wp.array(dtype=F64),
        unknown_mask: wp.array(dtype=wp.int32),
        n_nodes: int,
        n_comp: int,
        x: wp.array(dtype=F64),
        r_vec: wp.array(dtype=F64),
        z_vec: wp.array(dtype=F64),
        rz_new: wp.array(dtype=F64),
    ):
        tid = wp.tid()
        if tid >= n_comp * n_nodes:
            return
        c = tid // n_nodes
        n = tid - c * n_nodes
        m = 0 if c == 0 else (c + 1) // 2
        m_idx = m * n_nodes + n
        if unknown_mask[m_idx] == 0:
            return
        a = alpha[c]
        x[tid] = x[tid] + a * p_vec[tid]
        r_next = r_vec[tid] - a * Ap_vec[tid]
        r_vec[tid] = r_next
        z_next = inv_diag[m_idx] * r_next
        z_vec[tid] = z_next
        wp.atomic_add(rz_new, c, r_next * z_next)

    @wp.kernel
    def modal_pcg_beta_kernel(
        rz: wp.array(dtype=F64),
        rz_new: wp.array(dtype=F64),
        n_comp: int,
        beta: wp.array(dtype=F64),
    ):
        c = wp.tid()
        if c >= n_comp:
            return
        denom = rz[c]
        rzn = rz_new[c]
        if denom > F64(1.0e-300):
            beta[c] = rzn / denom
        else:
            beta[c] = F64(0.0)
        rz[c] = rzn

    @wp.kernel
    def modal_pcg_direction_kernel(
        beta: wp.array(dtype=F64),
        z_vec: wp.array(dtype=F64),
        unknown_mask: wp.array(dtype=wp.int32),
        n_nodes: int,
        n_comp: int,
        p_vec: wp.array(dtype=F64),
    ):
        tid = wp.tid()
        if tid >= n_comp * n_nodes:
            return
        c = tid // n_nodes
        n = tid - c * n_nodes
        m = 0 if c == 0 else (c + 1) // 2
        if unknown_mask[m * n_nodes + n] == 0:
            p_vec[tid] = F64(0.0)
            return
        p_vec[tid] = z_vec[tid] + beta[c] * p_vec[tid]

    @wp.kernel
    def modal_pcg_finalize_kernel(
        x: wp.array(dtype=F64),
        bc_comp: wp.array(dtype=F64),
        rhs: wp.array(dtype=F64),
        diag: wp.array(dtype=F64),
        mass: wp.array(dtype=F64),
        cond_r: wp.array(dtype=F64),
        cond_z: wp.array(dtype=F64),
        unknown_mask: wp.array(dtype=wp.int32),
        nr: int,
        nz: int,
        n_nodes: int,
        n_comp: int,
        phi_cos: wp.array(dtype=F64),
        phi_sin: wp.array(dtype=F64),
        res_norm2: wp.array(dtype=F64),
    ):
        """Scatter solved unknowns + Dirichlet BCs into ``(phi_cos, phi_sin)`` and accumulate true residual."""

        tid = wp.tid()
        if tid >= n_comp * n_nodes:
            return
        c = tid // n_nodes
        n = tid - c * n_nodes
        m = 0 if c == 0 else (c + 1) // 2
        is_sin = 0 if c == 0 else (1 - (c % 2))
        m_idx = m * n_nodes + n

        is_unk = unknown_mask[m_idx]
        val = bc_comp[tid] + (x[tid] if is_unk != 0 else F64(0.0))

        stride = nz + 1
        i = n // stride
        if m >= 1 and i == 0:
            val = F64(0.0)

        if is_sin == 0:
            phi_cos[m_idx] = val
            if m == 0:
                phi_sin[m_idx] = F64(0.0)
        else:
            phi_sin[m_idx] = val

        if is_unk != 0:
            ax = _apply_mode_matvec_at(c, m, n, nr, nz, n_nodes, x, diag, mass, cond_r, cond_z)
            res = rhs[tid] - ax
            wp.atomic_add(res_norm2, c, res * res)

    # -------------------------------------------------- Modal 3D E-field Kernel

    @wp.func
    def _fd_grad_r_at(
        off: int,
        i: int,
        j: int,
        nr: int,
        stride: int,
        dr: F64,
        phi: wp.array(dtype=F64),
        plasma_node: wp.array(dtype=wp.int32),
    ) -> F64:
        n = i * stride + j
        if plasma_node[n] == 0:
            return F64(0.0)
        has_m1 = (i > 0) and (plasma_node[n - stride] != 0)
        has_p1 = (i < nr) and (plasma_node[n + stride] != 0)
        if has_m1 and has_p1:
            return -(phi[off + n + stride] - phi[off + n - stride]) * (F64(0.5) / dr)
        if has_p1:
            if (i + 2 <= nr) and (plasma_node[n + 2 * stride] != 0):
                return -(
                    F64(-3.0) * phi[off + n]
                    + F64(4.0) * phi[off + n + stride]
                    - phi[off + n + 2 * stride]
                ) * (F64(0.5) / dr)
            return -(phi[off + n + stride] - phi[off + n]) / dr
        if has_m1:
            if (i - 2 >= 0) and (plasma_node[n - 2 * stride] != 0):
                return -(
                    F64(3.0) * phi[off + n]
                    - F64(4.0) * phi[off + n - stride]
                    + phi[off + n - 2 * stride]
                ) * (F64(0.5) / dr)
            return -(phi[off + n] - phi[off + n - stride]) / dr
        return F64(0.0)

    @wp.func
    def _fd_grad_z_at(
        off: int,
        i: int,
        j: int,
        nz: int,
        stride: int,
        dz: F64,
        phi: wp.array(dtype=F64),
        plasma_node: wp.array(dtype=wp.int32),
    ) -> F64:
        n = i * stride + j
        if plasma_node[n] == 0:
            return F64(0.0)
        has_m1 = (j > 0) and (plasma_node[n - 1] != 0)
        has_p1 = (j < nz) and (plasma_node[n + 1] != 0)
        if has_m1 and has_p1:
            return -(phi[off + n + 1] - phi[off + n - 1]) * (F64(0.5) / dz)
        if has_p1:
            if (j + 2 <= nz) and (plasma_node[n + 2] != 0):
                return -(
                    F64(-3.0) * phi[off + n]
                    + F64(4.0) * phi[off + n + 1]
                    - phi[off + n + 2]
                ) * (F64(0.5) / dz)
            return -(phi[off + n + 1] - phi[off + n]) / dz
        if has_m1:
            if (j - 2 >= 0) and (plasma_node[n - 2] != 0):
                return -(
                    F64(3.0) * phi[off + n]
                    - F64(4.0) * phi[off + n - 1]
                    + phi[off + n - 2]
                ) * (F64(0.5) / dz)
            return -(phi[off + n] - phi[off + n - 1]) / dz
        return F64(0.0)

    @wp.kernel
    def modal_compute_efield_kernel(
        phi_cos: wp.array(dtype=F64),
        phi_sin: wp.array(dtype=F64),
        plasma_node: wp.array(dtype=wp.int32),
        r_nodes: wp.array(dtype=F64),
        dr: F64,
        dz: F64,
        nr: int,
        nz: int,
        n_modes: int,
        inv_sector: F64,
        e_r_cos: wp.array(dtype=F64),
        e_r_sin: wp.array(dtype=F64),
        e_theta_cos: wp.array(dtype=F64),
        e_theta_sin: wp.array(dtype=F64),
        e_z_cos: wp.array(dtype=F64),
        e_z_sin: wp.array(dtype=F64),
    ):
        """Compute nodal modal ``(E_r, E_theta, E_z)`` cosine/sine arrays on GPU."""

        tid = wp.tid()
        stride = nz + 1
        n_nodes = (nr + 1) * stride
        if tid >= n_modes * n_nodes:
            return
        m = tid // n_nodes
        n = tid - m * n_nodes
        i = n // stride
        j = n - i * stride

        if plasma_node[n] == 0:
            e_r_cos[tid] = F64(0.0)
            e_r_sin[tid] = F64(0.0)
            e_theta_cos[tid] = F64(0.0)
            e_theta_sin[tid] = F64(0.0)
            e_z_cos[tid] = F64(0.0)
            e_z_sin[tid] = F64(0.0)
            return

        off = m * n_nodes
        er_c = _fd_grad_r_at(off, i, j, nr, stride, dr, phi_cos, plasma_node)
        ez_c = _fd_grad_z_at(off, i, j, nz, stride, dz, phi_cos, plasma_node)

        if m == 0:
            if i == 0:
                er_c = F64(0.0)
            e_r_cos[tid] = er_c
            e_r_sin[tid] = F64(0.0)
            e_z_cos[tid] = ez_c
            e_z_sin[tid] = F64(0.0)
            e_theta_cos[tid] = F64(0.0)
            e_theta_sin[tid] = F64(0.0)
            return

        er_s = _fd_grad_r_at(off, i, j, nr, stride, dr, phi_sin, plasma_node)
        ez_s = _fd_grad_z_at(off, i, j, nz, stride, dz, phi_sin, plasma_node)

        m_eff = F64(m) * inv_sector
        is_dipole = wp.abs(m_eff - F64(1.0)) <= F64(1.0e-12)
        if i == 0:
            if is_dipole:
                et_c = er_s
                et_s = -er_c
            else:
                er_c = F64(0.0)
                er_s = F64(0.0)
                et_c = F64(0.0)
                et_s = F64(0.0)
        else:
            inv_r = F64(1.0) / r_nodes[i]
            et_c = -(m_eff * inv_r) * phi_sin[tid]
            et_s = +(m_eff * inv_r) * phi_cos[tid]

        e_r_cos[tid] = er_c
        e_r_sin[tid] = er_s
        e_theta_cos[tid] = et_c
        e_theta_sin[tid] = et_s
        e_z_cos[tid] = ez_c
        e_z_sin[tid] = ez_s

    # -------------------------------------------------- Spectral 3D Field Gather

    @wp.func
    def _gather_spectral_efield_cic(
        rp: F64,
        zp: F64,
        thp: F64,
        dr: F64,
        dz: F64,
        z_min: F64,
        nr: int,
        nz: int,
        max_mode: int,
        inv_sector: F64,
        gather_mode: int,
        phi_cos: wp.array(dtype=F64),
        phi_sin: wp.array(dtype=F64),
        e_r_cos: wp.array(dtype=F64),
        e_r_sin: wp.array(dtype=F64),
        e_z_cos: wp.array(dtype=F64),
        e_z_sin: wp.array(dtype=F64),
    ) -> wp.vec3d:
        """Exact 3D spectral-azimuthal CIC electric field gather with register Chebyshev recurrence.

        Evaluates ``(E_r, E_theta, E_z)`` at ``(rp, thp, zp)``, computing ``E_theta`` directly from
        ``-(1/r) dphi/dtheta = (1/r) sum_{m>=1} m_eff (phi_cos_m sin(m_eff th) - phi_sin_m cos(m_eff th))``
        with the exact singularity-free limit in the axis cell ``i == 0`` where ``phi_m(0, z) == 0``.
        """

        fr = rp / dr
        fz = (zp - z_min) / dz
        i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
        j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        s = wp.clamp(fr - F64(i), F64(0.0), F64(1.0))
        t = wp.clamp(fz - F64(j), F64(0.0), F64(1.0))
        om_s = F64(1.0) - s
        om_t = F64(1.0) - t
        w00 = om_s * om_t
        w10 = s * om_t
        w01 = om_s * t
        w11 = s * t

        stride = nz + 1
        n_nodes = (nr + 1) * stride
        b00 = i * stride + j
        b10 = b00 + stride
        b01 = b00 + 1
        b11 = b10 + 1

        inv_dr = F64(1.0) / dr
        inv_dz = F64(1.0) / dz

        # Mode m = 0
        if gather_mode == 0:
            er = w00 * e_r_cos[b00] + w10 * e_r_cos[b10] + w01 * e_r_cos[b01] + w11 * e_r_cos[b11]
            ez = w00 * e_z_cos[b00] + w10 * e_z_cos[b10] + w01 * e_z_cos[b01] + w11 * e_z_cos[b11]
        else:
            p00 = phi_cos[b00]
            p10 = phi_cos[b10]
            p01 = phi_cos[b01]
            p11 = phi_cos[b11]
            er = -(om_t * (p10 - p00) + t * (p11 - p01)) * inv_dr
            ez = -(om_s * (p01 - p00) + s * (p11 - p10)) * inv_dz
        et = F64(0.0)

        if max_mode >= 1:
            th = thp * inv_sector
            c1 = wp.cos(th)
            s1 = wp.sin(th)
            two_c1 = F64(2.0) * c1
            c_prev = F64(1.0)
            s_prev = F64(0.0)
            c_curr = c1
            s_curr = s1

            use_axis_limit = (i == 0) or (rp <= F64(1.0e-14) * dr)
            inv_r = inv_dr if use_axis_limit else (F64(1.0) / rp)

            for m in range(1, max_mode + 1):
                off = m * n_nodes
                o00 = off + b00
                o10 = off + b10
                o01 = off + b01
                o11 = off + b11

                if gather_mode == 0:
                    erc = w00 * e_r_cos[o00] + w10 * e_r_cos[o10] + w01 * e_r_cos[o01] + w11 * e_r_cos[o11]
                    ers = w00 * e_r_sin[o00] + w10 * e_r_sin[o10] + w01 * e_r_sin[o01] + w11 * e_r_sin[o11]
                    ezc = w00 * e_z_cos[o00] + w10 * e_z_cos[o10] + w01 * e_z_cos[o01] + w11 * e_z_cos[o11]
                    ezs = w00 * e_z_sin[o00] + w10 * e_z_sin[o10] + w01 * e_z_sin[o01] + w11 * e_z_sin[o11]
                else:
                    pc00 = phi_cos[o00]
                    pc10 = phi_cos[o10]
                    pc01 = phi_cos[o01]
                    pc11 = phi_cos[o11]
                    ps00 = phi_sin[o00]
                    ps10 = phi_sin[o10]
                    ps01 = phi_sin[o01]
                    ps11 = phi_sin[o11]
                    erc = -(om_t * (pc10 - pc00) + t * (pc11 - pc01)) * inv_dr
                    ers = -(om_t * (ps10 - ps00) + t * (ps11 - ps01)) * inv_dr
                    ezc = -(om_s * (pc01 - pc00) + s * (pc11 - pc10)) * inv_dz
                    ezs = -(om_s * (ps01 - ps00) + s * (ps11 - ps10)) * inv_dz

                er = er + erc * c_curr + ers * s_curr
                ez = ez + ezc * c_curr + ezs * s_curr

                # Exact E_theta = -(1/r) dphi/dtheta directly from modal potentials
                m_eff = F64(m) * inv_sector
                if use_axis_limit:
                    # In axis cell i == 0, phi_m(0, z) == 0 identically, so
                    # phi_m(r, z) / r == ((1 - t) * phi_m(1, j) + t * phi_m(1, j+1)) / dr
                    phi_c_over_r = (om_t * phi_cos[o10] + t * phi_cos[o11]) * inv_dr
                    phi_s_over_r = (om_t * phi_sin[o10] + t * phi_sin[o11]) * inv_dr
                    et = et + m_eff * (phi_c_over_r * s_curr - phi_s_over_r * c_curr)
                else:
                    phi_c_p = (
                        w00 * phi_cos[o00]
                        + w10 * phi_cos[o10]
                        + w01 * phi_cos[o01]
                        + w11 * phi_cos[o11]
                    )
                    phi_s_p = (
                        w00 * phi_sin[o00]
                        + w10 * phi_sin[o10]
                        + w01 * phi_sin[o01]
                        + w11 * phi_sin[o11]
                    )
                    et = et + (m_eff * inv_r) * (phi_c_p * s_curr - phi_s_p * c_curr)

                c_next = two_c1 * c_curr - c_prev
                s_next = two_c1 * s_curr - s_prev
                c_prev = c_curr
                s_prev = s_curr
                c_curr = c_next
                s_curr = s_next

        return wp.vec3d(er, et, ez)

    @wp.func
    def _gather_spectral_efield_tsc(
        rp: F64,
        zp: F64,
        thp: F64,
        dr: F64,
        dz: F64,
        z_min: F64,
        nr: int,
        nz: int,
        max_mode: int,
        inv_sector: F64,
        gather_mode: int,
        fold_map: wp.array(dtype=wp.int32),
        phi_cos: wp.array(dtype=F64),
        phi_sin: wp.array(dtype=F64),
        e_r_cos: wp.array(dtype=F64),
        e_r_sin: wp.array(dtype=F64),
        e_z_cos: wp.array(dtype=F64),
        e_z_sin: wp.array(dtype=F64),
    ) -> wp.vec3d:
        """Exact 3D spectral-azimuthal 2nd-order TSC electric field gather."""

        stride = nz + 1
        n_r_nodes = nr + 1
        n_z_nodes = nz + 1
        n_nodes = n_r_nodes * n_z_nodes

        ur = wp.clamp(rp / dr, F64(0.0), F64(nr))
        uz = wp.clamp((zp - z_min) / dz, F64(0.0), F64(nz))
        kr = wp.clamp(int(wp.floor(ur + F64(0.5))), 0, nr)
        kz = wp.clamp(int(wp.floor(uz + F64(0.5))), 0, nz)
        dr_off = ur - F64(kr)
        dz_off = uz - F64(kz)

        inv_dr = F64(1.0) / dr
        inv_dz = F64(1.0) / dz

        hrm = F64(0.5) - dr_off
        hrp = F64(0.5) + dr_off
        wr0 = F64(0.5) * hrm * hrm
        wr1 = F64(0.75) - dr_off * dr_off
        wr2 = F64(0.5) * hrp * hrp
        dwr0 = -hrm * inv_dr
        dwr1 = (F64(-2.0) * dr_off) * inv_dr
        dwr2 = hrp * inv_dr

        hzm = F64(0.5) - dz_off
        hzp = F64(0.5) + dz_off
        wz0 = F64(0.5) * hzm * hzm
        wz1 = F64(0.75) - dz_off * dz_off
        wz2 = F64(0.5) * hzp * hzp
        dwz0 = -hzm * inv_dz
        dwz1 = (F64(-2.0) * dz_off) * inv_dz
        dwz2 = hzp * inv_dz

        ir_m1_raw = kr - 1
        ir_reflected = 1 if ir_m1_raw < 0 else 0
        ir0 = 1 if ir_m1_raw < 0 else ir_m1_raw
        ir1 = kr
        ir2 = kr + 1 if kr + 1 < n_r_nodes else nr

        iz0 = kz - 1 if kz > 0 else 0
        iz1 = kz
        iz2 = kz + 1 if kz + 1 < n_z_nodes else nz

        n00 = fold_map[ir0 * stride + iz0]
        n01 = fold_map[ir0 * stride + iz1]
        n02 = fold_map[ir0 * stride + iz2]
        n10 = fold_map[ir1 * stride + iz0]
        n11 = fold_map[ir1 * stride + iz1]
        n12 = fold_map[ir1 * stride + iz2]
        n20 = fold_map[ir2 * stride + iz0]
        n21 = fold_map[ir2 * stride + iz1]
        n22 = fold_map[ir2 * stride + iz2]

        # m = 0 (even parity across r = 0 for phi & Ez, odd parity for Er)
        p_er0 = F64(-1.0) if ir_reflected != 0 else F64(1.0)
        if gather_mode == 0:
            er = (
                p_er0 * wr0 * (wz0 * e_r_cos[n00] + wz1 * e_r_cos[n01] + wz2 * e_r_cos[n02])
                + wr1 * (wz0 * e_r_cos[n10] + wz1 * e_r_cos[n11] + wz2 * e_r_cos[n12])
                + wr2 * (wz0 * e_r_cos[n20] + wz1 * e_r_cos[n21] + wz2 * e_r_cos[n22])
            )
            ez = (
                wr0 * (wz0 * e_z_cos[n00] + wz1 * e_z_cos[n01] + wz2 * e_z_cos[n02])
                + wr1 * (wz0 * e_z_cos[n10] + wz1 * e_z_cos[n11] + wz2 * e_z_cos[n12])
                + wr2 * (wz0 * e_z_cos[n20] + wz1 * e_z_cos[n21] + wz2 * e_z_cos[n22])
            )
        else:
            er = -(
                dwr0 * (wz0 * phi_cos[n00] + wz1 * phi_cos[n01] + wz2 * phi_cos[n02])
                + dwr1 * (wz0 * phi_cos[n10] + wz1 * phi_cos[n11] + wz2 * phi_cos[n12])
                + dwr2 * (wz0 * phi_cos[n20] + wz1 * phi_cos[n21] + wz2 * phi_cos[n22])
            )
            ez = -(
                wr0 * (dwz0 * phi_cos[n00] + dwz1 * phi_cos[n01] + dwz2 * phi_cos[n02])
                + wr1 * (dwz0 * phi_cos[n10] + dwz1 * phi_cos[n11] + dwz2 * phi_cos[n12])
                + wr2 * (dwz0 * phi_cos[n20] + dwz1 * phi_cos[n21] + dwz2 * phi_cos[n22])
            )
        et = F64(0.0)

        if max_mode >= 1:
            th = thp * inv_sector
            c1 = wp.cos(th)
            s1 = wp.sin(th)
            two_c1 = F64(2.0) * c1
            c_prev = F64(1.0)
            s_prev = F64(0.0)
            c_curr = c1
            s_curr = s1
            at_axis = rp <= F64(1.0e-12) * dr

            for m in range(1, max_mode + 1):
                off = m * n_nodes
                p_phi = F64(-1.0) if (ir_reflected != 0 and (m % 2) == 1) else F64(1.0)
                p_er = -p_phi if ir_reflected != 0 else F64(1.0)

                if gather_mode == 0:
                    erc = (
                        p_er * wr0 * (wz0 * e_r_cos[off + n00] + wz1 * e_r_cos[off + n01] + wz2 * e_r_cos[off + n02])
                        + wr1 * (wz0 * e_r_cos[off + n10] + wz1 * e_r_cos[off + n11] + wz2 * e_r_cos[off + n12])
                        + wr2 * (wz0 * e_r_cos[off + n20] + wz1 * e_r_cos[off + n21] + wz2 * e_r_cos[off + n22])
                    )
                    ers = (
                        p_er * wr0 * (wz0 * e_r_sin[off + n00] + wz1 * e_r_sin[off + n01] + wz2 * e_r_sin[off + n02])
                        + wr1 * (wz0 * e_r_sin[off + n10] + wz1 * e_r_sin[off + n11] + wz2 * e_r_sin[off + n12])
                        + wr2 * (wz0 * e_r_sin[off + n20] + wz1 * e_r_sin[off + n21] + wz2 * e_r_sin[off + n22])
                    )
                    ezc = (
                        p_phi * wr0 * (wz0 * e_z_cos[off + n00] + wz1 * e_z_cos[off + n01] + wz2 * e_z_cos[off + n02])
                        + wr1 * (wz0 * e_z_cos[off + n10] + wz1 * e_z_cos[off + n11] + wz2 * e_z_cos[off + n12])
                        + wr2 * (wz0 * e_z_cos[off + n20] + wz1 * e_z_cos[off + n21] + wz2 * e_z_cos[off + n22])
                    )
                    ezs = (
                        p_phi * wr0 * (wz0 * e_z_sin[off + n00] + wz1 * e_z_sin[off + n01] + wz2 * e_z_sin[off + n02])
                        + wr1 * (wz0 * e_z_sin[off + n10] + wz1 * e_z_sin[off + n11] + wz2 * e_z_sin[off + n12])
                        + wr2 * (wz0 * e_z_sin[off + n20] + wz1 * e_z_sin[off + n21] + wz2 * e_z_sin[off + n22])
                    )
                else:
                    erc = -(
                        p_phi * dwr0 * (wz0 * phi_cos[off + n00] + wz1 * phi_cos[off + n01] + wz2 * phi_cos[off + n02])
                        + dwr1 * (wz0 * phi_cos[off + n10] + wz1 * phi_cos[off + n11] + wz2 * phi_cos[off + n12])
                        + dwr2 * (wz0 * phi_cos[off + n20] + wz1 * phi_cos[off + n21] + wz2 * phi_cos[off + n22])
                    )
                    ers = -(
                        p_phi * dwr0 * (wz0 * phi_sin[off + n00] + wz1 * phi_sin[off + n01] + wz2 * phi_sin[off + n02])
                        + dwr1 * (wz0 * phi_sin[off + n10] + wz1 * phi_sin[off + n11] + wz2 * phi_sin[off + n12])
                        + dwr2 * (wz0 * phi_sin[off + n20] + wz1 * phi_sin[off + n21] + wz2 * phi_sin[off + n22])
                    )
                    ezc = -(
                        p_phi * wr0 * (dwz0 * phi_cos[off + n00] + dwz1 * phi_cos[off + n01] + dwz2 * phi_cos[off + n02])
                        + wr1 * (dwz0 * phi_cos[off + n10] + dwz1 * phi_cos[off + n11] + dwz2 * phi_cos[off + n12])
                        + wr2 * (dwz0 * phi_cos[off + n20] + dwz1 * phi_cos[off + n21] + dwz2 * phi_cos[off + n22])
                    )
                    ezs = -(
                        p_phi * wr0 * (dwz0 * phi_sin[off + n00] + dwz1 * phi_sin[off + n01] + dwz2 * phi_sin[off + n02])
                        + wr1 * (dwz0 * phi_sin[off + n10] + dwz1 * phi_sin[off + n11] + dwz2 * phi_sin[off + n12])
                        + wr2 * (dwz0 * phi_sin[off + n20] + dwz1 * phi_sin[off + n21] + dwz2 * phi_sin[off + n22])
                    )

                er = er + erc * c_curr + ers * s_curr
                ez = ez + ezc * c_curr + ezs * s_curr

                m_eff = F64(m) * inv_sector
                if at_axis:
                    if wp.abs(m_eff - F64(1.0)) <= F64(1.0e-12):
                        et = et + ers * c_curr - erc * s_curr
                else:
                    phi_c_p = (
                        p_phi * wr0 * (wz0 * phi_cos[off + n00] + wz1 * phi_cos[off + n01] + wz2 * phi_cos[off + n02])
                        + wr1 * (wz0 * phi_cos[off + n10] + wz1 * phi_cos[off + n11] + wz2 * phi_cos[off + n12])
                        + wr2 * (wz0 * phi_cos[off + n20] + wz1 * phi_cos[off + n21] + wz2 * phi_cos[off + n22])
                    )
                    phi_s_p = (
                        p_phi * wr0 * (wz0 * phi_sin[off + n00] + wz1 * phi_sin[off + n01] + wz2 * phi_sin[off + n02])
                        + wr1 * (wz0 * phi_sin[off + n10] + wz1 * phi_sin[off + n11] + wz2 * phi_sin[off + n12])
                        + wr2 * (wz0 * phi_sin[off + n20] + wz1 * phi_sin[off + n21] + wz2 * phi_sin[off + n22])
                    )
                    et = et + (m_eff / rp) * (phi_c_p * s_curr - phi_s_p * c_curr)

                c_next = two_c1 * c_curr - c_prev
                s_next = two_c1 * s_curr - s_prev
                c_prev = c_curr
                s_prev = s_curr
                c_curr = c_next
                s_curr = s_next

        return wp.vec3d(er, et, ez)

    @wp.kernel
    def gather_spectral_efield_kernel(
        r: wp.array(dtype=F64),
        theta: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        n_part: int,
        dr: F64,
        dz: F64,
        z_min: F64,
        nr: int,
        nz: int,
        max_mode: int,
        inv_sector: F64,
        shape_order: int,
        gather_mode: int,
        fold_map: wp.array(dtype=wp.int32),
        phi_cos: wp.array(dtype=F64),
        phi_sin: wp.array(dtype=F64),
        e_r_cos: wp.array(dtype=F64),
        e_r_sin: wp.array(dtype=F64),
        e_z_cos: wp.array(dtype=F64),
        e_z_sin: wp.array(dtype=F64),
        out_er: wp.array(dtype=F64),
        out_et: wp.array(dtype=F64),
        out_ez: wp.array(dtype=F64),
    ):
        """Standalone GPU kernel evaluating exact 3D ``(E_r, E_theta, E_z)`` at particle coordinates."""

        p = wp.tid()
        if p >= n_part:
            return
        if shape_order == 1:
            ef = _gather_spectral_efield_cic(
                r[p], z[p], theta[p], dr, dz, z_min, nr, nz, max_mode, inv_sector, gather_mode,
                phi_cos, phi_sin, e_r_cos, e_r_sin, e_z_cos, e_z_sin,
            )
        else:
            ef = _gather_spectral_efield_tsc(
                r[p], z[p], theta[p], dr, dz, z_min, nr, nz, max_mode, inv_sector, gather_mode,
                fold_map, phi_cos, phi_sin, e_r_cos, e_r_sin, e_z_cos, e_z_sin,
            )
        out_er[p] = ef[0]
        out_et[p] = ef[1]
        out_ez[p] = ef[2]

    # -------------------------------------------------- 3D Cylindrical Boris Push

    @wp.func
    def _gather_b2d_at(
        rp: F64,
        zp: F64,
        dr: F64,
        dz: F64,
        z_min: F64,
        nr: int,
        nz: int,
        b_r: wp.array(dtype=F64),
        b_theta: wp.array(dtype=F64),
        b_z: wp.array(dtype=F64),
    ) -> wp.vec3d:
        fr = rp / dr
        fz = (zp - z_min) / dz
        i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
        j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        s = wp.clamp(fr - F64(i), F64(0.0), F64(1.0))
        t = wp.clamp(fz - F64(j), F64(0.0), F64(1.0))
        om_s = F64(1.0) - s
        om_t = F64(1.0) - t
        w00 = om_s * om_t
        w10 = s * om_t
        w01 = om_s * t
        w11 = s * t
        stride = nz + 1
        b00 = i * stride + j
        b10 = b00 + stride
        b01 = b00 + 1
        b11 = b10 + 1
        br = w00 * b_r[b00] + w10 * b_r[b10] + w01 * b_r[b01] + w11 * b_r[b11]
        bt = w00 * b_theta[b00] + w10 * b_theta[b10] + w01 * b_theta[b01] + w11 * b_theta[b11]
        bz = w00 * b_z[b00] + w10 * b_z[b10] + w01 * b_z[b01] + w11 * b_z[b11]
        return wp.vec3d(br, bt, bz)

    @wp.kernel
    def push_boris_3d_kernel(
        r: wp.array(dtype=F64),
        theta: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64),
        vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64),
        w: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        n_part: int,
        charge_c: F64,
        mass_kg: F64,
        q_macro: F64,
        dt: F64,
        dr: F64,
        dz: F64,
        z_min: F64,
        z_max: F64,
        nr: int,
        nz: int,
        max_mode: int,
        theta_span: F64,
        inv_sector: F64,
        shape_order: int,
        gather_mode: int,
        relativistic: int,
        boundary_mode: int,
        dielectric_wall_charging: int,
        cathode_replenish: int,
        v_th_replenish: F64,
        ioniz_z_min: F64,
        ioniz_z_max: F64,
        mcc_prob: F64,
        seed_arr: wp.array(dtype=wp.int32),
        fold_map: wp.array(dtype=wp.int32),
        plasma_cell: wp.array(dtype=wp.int32),
        wall_node: wp.array(dtype=wp.int32),
        wall_r_cell: wp.array(dtype=F64),
        phi_cos: wp.array(dtype=F64),
        phi_sin: wp.array(dtype=F64),
        e_r_cos: wp.array(dtype=F64),
        e_r_sin: wp.array(dtype=F64),
        e_z_cos: wp.array(dtype=F64),
        e_z_sin: wp.array(dtype=F64),
        b_r: wp.array(dtype=F64),
        b_theta: wp.array(dtype=F64),
        b_z: wp.array(dtype=F64),
        abs_counts: wp.array(dtype=wp.int32),
        surf_q_cos: wp.array(dtype=F64),
        surf_q_sin: wp.array(dtype=F64),
    ):
        """Exact 3D3V cylindrical Boris push + singularity-free azimuthal advance + boundaries + optional MCC."""

        p = wp.tid()
        if p >= n_part or alive[p] == 0:
            return

        rp = r[p]
        thp = theta[p]
        zp = z[p]
        vrp = vr[p]
        vtp = vt[p]
        vzp = vz[p]

        # 1. Exact spectral 3D electric field gather
        if shape_order == 1:
            ef = _gather_spectral_efield_cic(
                rp, zp, thp, dr, dz, z_min, nr, nz, max_mode, inv_sector, gather_mode,
                phi_cos, phi_sin, e_r_cos, e_r_sin, e_z_cos, e_z_sin,
            )
        else:
            ef = _gather_spectral_efield_tsc(
                rp, zp, thp, dr, dz, z_min, nr, nz, max_mode, inv_sector, gather_mode,
                fold_map, phi_cos, phi_sin, e_r_cos, e_r_sin, e_z_cos, e_z_sin,
            )
        er = ef[0]
        et = ef[1]
        ez = ef[2]

        # 2. Bilinear axisymmetric magnetic field gather
        bf = _gather_b2d_at(rp, zp, dr, dz, z_min, nr, nz, b_r, b_theta, b_z)
        br = bf[0]
        bt = bf[1]
        bz = bf[2]

        # 3. Exact 3D3V Boris velocity push in the particle's local meridional frame
        half_kick = charge_c * dt / (F64(2.0) * mass_kg)
        if relativistic != 0:
            inv_c2 = F64(_INV_C2)
            speed2 = vrp * vrp + vtp * vtp + vzp * vzp
            gamma = F64(1.0) / wp.sqrt(wp.max(F64(1.0) - speed2 * inv_c2, F64(1.0e-15)))
            ur = gamma * vrp
            ut = gamma * vtp
            uz = gamma * vzp

            um_r = ur + half_kick * er
            um_t = ut + half_kick * et
            um_z = uz + half_kick * ez

            gamma_m = wp.sqrt(F64(1.0) + (um_r * um_r + um_t * um_t + um_z * um_z) * inv_c2)
            b_coeff = half_kick / gamma_m
            tr = b_coeff * br
            tt = b_coeff * bt
            tz = b_coeff * bz
            inv_1pt2 = F64(2.0) / (F64(1.0) + tr * tr + tt * tt + tz * tz)
            sr = inv_1pt2 * tr
            st = inv_1pt2 * tt
            sz = inv_1pt2 * tz

            up_r = um_r + (um_t * tz - um_z * tt)
            up_t = um_t + (um_z * tr - um_r * tz)
            up_z = um_z + (um_r * tt - um_t * tr)

            u_pr = um_r + (up_t * sz - up_z * st)
            u_pt = um_t + (up_z * sr - up_r * sz)
            u_pz = um_z + (up_r * st - up_t * sr)

            un_r = u_pr + half_kick * er
            un_t = u_pt + half_kick * et
            un_z = u_pz + half_kick * ez

            gamma_n = wp.sqrt(F64(1.0) + (un_r * un_r + un_t * un_t + un_z * un_z) * inv_c2)
            vr_p = un_r / gamma_n
            vt_p = un_t / gamma_n
            vz_p = un_z / gamma_n
        else:
            vm_r = vrp + half_kick * er
            vm_t = vtp + half_kick * et
            vm_z = vzp + half_kick * ez

            tr = half_kick * br
            tt = half_kick * bt
            tz = half_kick * bz
            inv_1pt2 = F64(2.0) / (F64(1.0) + tr * tr + tt * tt + tz * tz)
            sr = inv_1pt2 * tr
            st = inv_1pt2 * tt
            sz = inv_1pt2 * tz

            vp_r = vm_r + (vm_t * tz - vm_z * tt)
            vp_t = vm_t + (vm_z * tr - vm_r * tz)
            vp_z = vm_z + (vm_r * tt - vm_t * tr)

            v_pr = vm_r + (vp_t * sz - vp_z * st)
            v_pt = vm_t + (vp_z * sr - vp_r * sz)
            v_pz = vm_z + (vp_r * st - vp_t * sr)

            vr_p = v_pr + half_kick * er
            vt_p = v_pt + half_kick * et
            vz_p = v_pz + half_kick * ez

        # 4. Singularity-free Cartesian-rotational cylindrical position advance
        x_pos = rp + vr_p * dt
        y_pos = vt_p * dt
        r_new = wp.sqrt(x_pos * x_pos + y_pos * y_pos)
        if r_new > F64(0.0):
            cos_a = x_pos / r_new
            sin_a = y_pos / r_new
            dtheta = wp.atan2(y_pos, x_pos)
        else:
            cos_a = F64(1.0)
            sin_a = F64(0.0)
            dtheta = F64(0.0)

        vr_new = vr_p * cos_a + vt_p * sin_a
        vt_new = -vr_p * sin_a + vt_p * cos_a
        vz_new = vz_p
        z_new = zp + vz_new * dt

        th_raw = thp + dtheta
        th_new = th_raw - theta_span * wp.floor(th_raw / theta_span)
        if th_new >= theta_span or th_new < F64(0.0):
            th_new = F64(0.0)

        # 5. Boundary enforcement (reflecting vs absorbing + optional dielectric modal charging)
        if boundary_mode == 1:
            eps_z = F64(1.0e-12) * dz
            eps_r = F64(1.0e-12) * dr
            if z_new < z_min:
                z_new = wp.clamp(F64(2.0) * z_min - z_new, z_min + eps_z, z_max - eps_z)
                vz_new = wp.abs(vz_new)
            elif z_new >= z_max:
                z_new = wp.clamp(F64(2.0) * z_max - z_new, z_min + eps_z, z_max - eps_z)
                vz_new = -wp.abs(vz_new)
            j_cell = wp.clamp(int(wp.floor((z_new - z_min) / dz)), 0, nz - 1)
            r_wall = wall_r_cell[j_cell]
            if r_new >= r_wall:
                r_new = wp.clamp(F64(2.0) * r_wall - r_new, F64(0.0), wp.max(r_wall - eps_r, F64(0.0)))
                vr_new = -wp.abs(vr_new)
        else:
            hit_type = 0
            if z_new < z_min:
                hit_type = 1
                wp.atomic_add(abs_counts, 0, 1)
            elif z_new >= z_max:
                hit_type = 2
                wp.atomic_add(abs_counts, 1, 1)
            else:
                i_cell = int(wp.floor(r_new / dr))
                j_cell = wp.clamp(int(wp.floor((z_new - z_min) / dz)), 0, nz - 1)
                in_plasma = (i_cell >= 0) and (i_cell < nr) and (plasma_cell[i_cell * nz + j_cell] != 0)
                if not in_plasma:
                    hit_type = 3
                    wp.atomic_add(abs_counts, 2, 1)
                    if dielectric_wall_charging != 0:
                        # Deposit modal surface charge on plasma-side wall nodes of impact cell
                        fr_c = wp.clamp(r_new / dr, F64(0.0), F64(nr) - F64(1.0e-12))
                        fz_c = wp.clamp((z_new - z_min) / dz, F64(0.0), F64(nz) - F64(1.0e-12))
                        ic = wp.clamp(int(wp.floor(fr_c)), 0, nr - 1)
                        jc = wp.clamp(int(wp.floor(fz_c)), 0, nz - 1)
                        sc = fr_c - F64(ic)
                        tc = fz_c - F64(jc)
                        stride = nz + 1
                        n_nodes = (nr + 1) * stride
                        b00 = ic * stride + jc
                        b10 = b00 + stride
                        b01 = b00 + 1
                        b11 = b10 + 1
                        ww00 = ((F64(1.0) - sc) * (F64(1.0) - tc)) if wall_node[b00] != 0 else F64(0.0)
                        ww10 = (sc * (F64(1.0) - tc)) if wall_node[b10] != 0 else F64(0.0)
                        ww01 = ((F64(1.0) - sc) * tc) if wall_node[b01] != 0 else F64(0.0)
                        ww11 = (sc * tc) if wall_node[b11] != 0 else F64(0.0)
                        wsum = ww00 + ww10 + ww01 + ww11
                        if wsum > F64(0.0):
                            qp = q_macro * w[p] / wsum
                            q00 = ww00 * qp
                            q10 = ww10 * qp
                            q01 = ww01 * qp
                            q11 = ww11 * qp
                            wp.atomic_add(surf_q_cos, b00, q00)
                            wp.atomic_add(surf_q_cos, b10, q10)
                            wp.atomic_add(surf_q_cos, b01, q01)
                            wp.atomic_add(surf_q_cos, b11, q11)
                            if max_mode >= 1:
                                th_w = th_new * inv_sector
                                c1 = wp.cos(th_w)
                                s1 = wp.sin(th_w)
                                two_c1 = F64(2.0) * c1
                                c_prev = F64(1.0)
                                s_prev = F64(0.0)
                                c_curr = c1
                                s_curr = s1
                                for m in range(1, max_mode + 1):
                                    off = m * n_nodes
                                    fc = F64(2.0) * c_curr
                                    fs = F64(2.0) * s_curr
                                    wp.atomic_add(surf_q_cos, off + b00, q00 * fc)
                                    wp.atomic_add(surf_q_cos, off + b10, q10 * fc)
                                    wp.atomic_add(surf_q_cos, off + b01, q01 * fc)
                                    wp.atomic_add(surf_q_cos, off + b11, q11 * fc)
                                    wp.atomic_add(surf_q_sin, off + b00, q00 * fs)
                                    wp.atomic_add(surf_q_sin, off + b10, q10 * fs)
                                    wp.atomic_add(surf_q_sin, off + b01, q01 * fs)
                                    wp.atomic_add(surf_q_sin, off + b11, q11 * fs)
                                    c_next = two_c1 * c_curr - c_prev
                                    s_next = two_c1 * s_curr - s_prev
                                    c_prev = c_curr
                                    s_prev = s_curr
                                    c_curr = c_next
                                    s_curr = s_next

            if hit_type != 0:
                if cathode_replenish == 0:
                    alive[p] = 0
                    return
                # Graph-safe in-place cathode emission / ionization-zone recycling
                rng_rep = wp.rand_init(seed_arr[0] ^ 0x2F6E2B1, p)
                u_r = wp.max(F64(wp.randf(rng_rep)), F64(1.0e-6))
                u_th = F64(wp.randf(rng_rep))
                u_z = F64(wp.randf(rng_rep))
                u1 = wp.max(F64(wp.randf(rng_rep)), F64(1.0e-12))
                u2 = F64(wp.randf(rng_rep))
                u3 = wp.max(F64(wp.randf(rng_rep)), F64(1.0e-12))
                u4 = F64(wp.randf(rng_rep))
                mag1 = wp.sqrt(F64(-2.0) * wp.log(u1))
                mag2 = wp.sqrt(F64(-2.0) * wp.log(u3))
                g1 = mag1 * wp.cos(F64(_TWO_PI) * u2)
                g2 = mag1 * wp.sin(F64(_TWO_PI) * u2)
                g3 = mag2 * wp.cos(F64(_TWO_PI) * u4)

                if charge_c < F64(0.0) and hit_type == 1:
                    # Anode-collected electron replenished at cathode/exit plane moving upstream
                    z_new = z_max - F64(0.5) * dz
                    vr_new = g1 * v_th_replenish
                    vt_new = g2 * v_th_replenish
                    vz_new = -wp.abs(g3) * v_th_replenish
                else:
                    # Ion beam / wall-loss particle recycled into the ionization zone
                    z_new = ioniz_z_min + u_z * (ioniz_z_max - ioniz_z_min)
                    vr_new = g1 * v_th_replenish
                    vt_new = g2 * v_th_replenish
                    vz_new = g3 * v_th_replenish

                j_sp = wp.clamp(int(wp.floor((z_new - z_min) / dz)), 0, nz - 1)
                rw_sp = wall_r_cell[j_sp]
                r_new = wp.clamp(
                    rw_sp * F64(0.95) * wp.sqrt(u_r),
                    F64(1.0e-4) * dr,
                    wp.max(rw_sp - F64(1.0e-4) * dr, F64(0.0)),
                )
                th_new = theta_span * u_th
                if th_new >= theta_span or th_new < F64(0.0):
                    th_new = F64(0.0)
                r[p] = r_new
                theta[p] = th_new
                z[p] = z_new
                vr[p] = vr_new
                vt[p] = vt_new
                vz[p] = vz_new
                return

        # 6. Optional isotropic elastic MCC neutral scattering (counter-based GPU RNG)
        if mcc_prob > F64(0.0):
            rng = wp.rand_init(seed_arr[0], p)
            if F64(wp.randf(rng)) < mcc_prob:
                cos_chi = F64(1.0) - F64(2.0) * F64(wp.randf(rng))
                sin_chi = wp.sqrt(wp.max(F64(0.0), F64(1.0) - cos_chi * cos_chi))
                phi_chi = F64(_TWO_PI) * F64(wp.randf(rng))
                speed = wp.sqrt(vr_new * vr_new + vt_new * vt_new + vz_new * vz_new)
                vr_new = speed * sin_chi * wp.cos(phi_chi)
                vt_new = speed * sin_chi * wp.sin(phi_chi)
                vz_new = speed * cos_chi

        r[p] = r_new
        theta[p] = th_new
        z[p] = z_new
        vr[p] = vr_new
        vt[p] = vt_new
        vz[p] = vz_new


# ---------------------------------------------------------------------------
# WarpAzimuthal3DEngine
# ---------------------------------------------------------------------------


class _SpeciesBuffers:
    """Device-resident 3D3V particle state ``(r, theta, z, vr, vt, vz, w, alive)``."""

    __slots__ = ("r", "theta", "z", "vr", "vt", "vz", "w", "alive", "count")

    def __init__(self, count: int, device: Any) -> None:
        assert wp is not None
        alloc = max(int(count), 1)
        self.count = int(count)
        self.r = wp.zeros(alloc, dtype=wp.float64, device=device)
        self.theta = wp.zeros(alloc, dtype=wp.float64, device=device)
        self.z = wp.zeros(alloc, dtype=wp.float64, device=device)
        self.vr = wp.zeros(alloc, dtype=wp.float64, device=device)
        self.vt = wp.zeros(alloc, dtype=wp.float64, device=device)
        self.vz = wp.zeros(alloc, dtype=wp.float64, device=device)
        self.w = wp.ones(alloc, dtype=wp.float64, device=device)
        self.alive = wp.zeros(alloc, dtype=wp.int32, device=device)


class WarpAzimuthal3DEngine:
    """GPU-accelerated 3D3V Spectral-Azimuthal Fourier-Mode Cylindrical PIC Engine.

    Eliminates tunable 2D anomalous Bohm alpha closures by resolving full 3D3V
    azimuthal modes ``m = 0 .. M_max`` self-consistently on CUDA/CPU Warp with
    zero ``sin/cos`` calls for ``m >= 2``, CUDA-graph-capturable step execution,
    and first-principles emergent ``alpha_eff(r, z)`` transport diagnostics.
    """

    def __init__(
        self,
        masks: MeshMasks,
        config: WarpAzimuthal3DConfig | None = None,
        *,
        potentials: BoundaryPotentials | None = None,
        boundary_phi_cos: np.ndarray | None = None,
        boundary_phi_sin: np.ndarray | None = None,
        dirichlet_mask: np.ndarray | None = None,
        b_r_t: np.ndarray | None = None,
        b_theta_t: np.ndarray | None = None,
        b_z_t: np.ndarray | None = None,
        device: str | Any = "auto",
    ) -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is required for WarpAzimuthal3DEngine")
        if not isinstance(masks, MeshMasks):
            raise PIC2DValidationError(f"masks must be MeshMasks, got {type(masks).__name__}")
        if potentials is not None and (boundary_phi_cos is not None or boundary_phi_sin is not None):
            raise PIC2DValidationError(
                "specify at most one of potentials or boundary_phi_cos/boundary_phi_sin"
            )

        self.masks: MeshMasks = masks
        self.grid: Grid2D = masks.grid
        self.config: WarpAzimuthal3DConfig = WarpAzimuthal3DConfig() if config is None else config
        self.device = _resolve_device(device)
        self.is_cuda: bool = bool(getattr(self.device, "is_cuda", str(self.device).startswith("cuda")))

        self.max_mode: int = self.config.max_mode
        self.n_modes: int = self.max_mode + 1
        self.n_comp: int = 2 * self.max_mode + 1
        self.sector_fraction: float = self.config.sector_fraction
        self.theta_span_rad: float = _TWO_PI * self.sector_fraction
        self.inv_sector: float = 1.0 / self.sector_fraction

        if self.config.poisson_solver == "auto":
            self.resolved_poisson_solver: Literal["direct", "gpu_pcg"] = (
                "gpu_pcg" if (self.is_cuda or self.config.use_cuda_graph) else "direct"
            )
        else:
            self.resolved_poisson_solver = self.config.poisson_solver

        if self.config.use_cuda_graph and self.resolved_poisson_solver != "gpu_pcg":
            raise PIC2DValidationError(
                "use_cuda_graph=True requires poisson_solver='gpu_pcg' (or 'auto')"
            )

        self.nr: int = self.grid.radial_cells
        self.nz: int = self.grid.axial_cells
        self.node_shape: tuple[int, int] = self.grid.node_shape
        self.n_nodes: int = int(np.prod(self.node_shape))
        self.modal_shape: tuple[int, int, int] = (self.n_modes, *self.node_shape)

        # AzimuthalPoisson3D bridge (exact direct modal LU solver + modal energy / operator oracle)
        n_theta_bridge = max(2 * self.max_mode + 2, 16)
        az_cfg = AzimuthalModeConfig(
            enabled=(self.max_mode > 0),
            n_theta=n_theta_bridge,
            max_mode=self.max_mode,
            sector_fraction=self.sector_fraction,
        )
        self.poisson_3d = AzimuthalPoisson3D(
            masks,
            az_cfg,
            dirichlet_mask=dirichlet_mask,
            relative_tolerance=self.config.poisson_relative_tolerance,
        )
        self.dirichlet_mask: np.ndarray = self.poisson_3d.dirichlet_mask

        # Species definitions
        self.electron = electron_species(self.config.macro_weight)
        self.ion = xenon_ion_species(self.config.macro_weight)

        # PCG iteration budget (auto-sized conservatively for <1e-13 convergence even in fixed graphs)
        if self.config.pcg_max_iters > 0:
            self._pcg_iters = self.config.pcg_max_iters
        else:
            self._pcg_iters = max(200, 8 * (self.nr + self.nz))

        # Static geometry & operator arrays on device
        self._init_static_device_arrays()

        # Boundary potentials
        self._potentials: BoundaryPotentials | None = None
        self._bc_cos_host = np.zeros(self.modal_shape, dtype=np.float64)
        self._bc_sin_host = np.zeros(self.modal_shape, dtype=np.float64)
        self._bc_comp_dev = wp.zeros(self.n_comp * self.n_nodes, dtype=wp.float64, device=self.device)
        if potentials is None and boundary_phi_cos is None and boundary_phi_sin is None:
            self.set_boundary_potentials(BoundaryPotentials(0.0, 0.0))
        else:
            self.set_boundary_potentials(
                potentials,
                boundary_phi_cos=boundary_phi_cos,
                boundary_phi_sin=boundary_phi_sin,
            )

        # Magnetic field arrays (2D axisymmetric on device, updated in-place via wp.copy)
        self._b_r_host = np.zeros(self.node_shape, dtype=np.float64)
        self._b_theta_host = np.zeros(self.node_shape, dtype=np.float64)
        self._b_z_host = np.zeros(self.node_shape, dtype=np.float64)
        self.b_r_dev = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.device)
        self.b_theta_dev = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.device)
        self.b_z_dev = wp.zeros(self.n_nodes, dtype=wp.float64, device=self.device)
        self.set_magnetic_field(
            np.zeros(self.node_shape, dtype=np.float64) if b_r_t is None else b_r_t,
            np.zeros(self.node_shape, dtype=np.float64) if b_z_t is None else b_z_t,
            b_theta_t,
        )

        # Modal field & solver scratch buffers on device
        self._init_modal_device_buffers()

        # Particle buffers (empty until load_particles)
        self._e_buf = _SpeciesBuffers(0, self.device)
        self._i_buf = _SpeciesBuffers(0, self.device)

        # Step, phase history, and CUDA graph state
        self.step_count: int = 0
        self.time_s: float = 0.0
        self._step_graph: Any | None = None
        self.graph_capture_count: int = 0
        self.graph_recapture_count: int = 0
        self.graph_launch_count: int = 0
        self._prev_phi_cos: np.ndarray | None = None
        self._prev_phi_sin: np.ndarray | None = None
        self._phase_delta_sum = np.zeros(self.n_modes, dtype=np.float64)
        self._phase_time_sum: float = 0.0
        self._last_diag_time_s: float | None = None
        self._last_max_res: float = 0.0

    def _init_static_device_arrays(self) -> None:
        assert wp is not None
        dev = self.device
        masks = self.masks

        eps_vol = _permittivity_weighted_volume(masks)
        mass_stack = np.zeros(self.modal_shape, dtype=np.float64)
        unk_stack = np.zeros(self.modal_shape, dtype=np.int32)
        inv_diag_stack = np.zeros(self.modal_shape, dtype=np.float64)

        for m in range(self.n_modes):
            mass_m = _mode_mass_array(masks, eps_vol, m, self.sector_fraction)
            unk_m = self.poisson_3d._unknown_masks[m]
            diag_m = masks.diagonal + mass_m
            mass_stack[m] = mass_m
            unk_stack[m] = unk_m.astype(np.int32)
            inv_d = np.zeros(self.node_shape, dtype=np.float64)
            inv_d[unk_m] = 1.0 / diag_m[unk_m]
            inv_diag_stack[m] = inv_d

        sector_shape_vol = self.sector_fraction * masks.shape_volume_m3
        inv_sector_shape_vol = np.where(
            masks.plasma_node & (sector_shape_vol > 0.0),
            1.0 / np.where(sector_shape_vol > 0.0, sector_shape_vol, 1.0),
            0.0,
        )
        plasma_geom_vol = np.where(masks.plasma_node, masks.geometric_volume_m3, 0.0)

        # Per-axial-cell reflecting wall radius
        geom = self.grid.geometry
        z_centers = self.grid.z_m[:-1] + 0.5 * self.grid.dz_m
        wall_r_cell = np.array(
            [
                geom.max_radius_m if (geom.has_plume and float(zv) >= geom.z_max_m) else geom.wall_radius_m(float(zv))
                for zv in z_centers
            ],
            dtype=np.float64,
        )
        fold_map = build_plasma_fold_map(masks)

        self._diag_dev = wp.array(np.ascontiguousarray(masks.diagonal, dtype=np.float64).ravel(), dtype=wp.float64, device=dev)
        self._mass_dev = wp.array(np.ascontiguousarray(mass_stack, dtype=np.float64).ravel(), dtype=wp.float64, device=dev)
        self._inv_diag_dev = wp.array(np.ascontiguousarray(inv_diag_stack, dtype=np.float64).ravel(), dtype=wp.float64, device=dev)
        self._cond_r_dev = wp.array(np.ascontiguousarray(masks.cond_r, dtype=np.float64).ravel(), dtype=wp.float64, device=dev)
        self._cond_z_dev = wp.array(np.ascontiguousarray(masks.cond_z, dtype=np.float64).ravel(), dtype=wp.float64, device=dev)
        self._unknown_dev = wp.array(np.ascontiguousarray(unk_stack, dtype=np.int32).ravel(), dtype=wp.int32, device=dev)
        self._plasma_node_dev = wp.array(np.ascontiguousarray(masks.plasma_node, dtype=np.int32).ravel(), dtype=wp.int32, device=dev)
        self._plasma_cell_dev = wp.array(np.ascontiguousarray(masks.plasma_cell, dtype=np.int32).ravel(), dtype=wp.int32, device=dev)
        # Include both stepped internal wall nodes and straight-bore outer radial Neumann wall nodes.
        outer_wall = np.zeros(self.node_shape, dtype=bool)
        outer_wall[-1, :] = masks.plasma_node[-1, :] & ~self.dirichlet_mask[-1, :]
        wall_charging_nodes = (masks.wall_node | outer_wall) & ~self.dirichlet_mask
        self._wall_node_dev = wp.array(np.ascontiguousarray(wall_charging_nodes, dtype=np.int32).ravel(), dtype=wp.int32, device=dev)
        self._wall_r_cell_dev = wp.array(np.ascontiguousarray(wall_r_cell, dtype=np.float64), dtype=wp.float64, device=dev)
        self._r_nodes_dev = wp.array(np.ascontiguousarray(self.grid.r_m, dtype=np.float64), dtype=wp.float64, device=dev)
        self._inv_sector_shape_vol_dev = wp.array(
            np.ascontiguousarray(inv_sector_shape_vol, dtype=np.float64).ravel(), dtype=wp.float64, device=dev
        )
        self._plasma_geom_vol_dev = wp.array(
            np.ascontiguousarray(plasma_geom_vol, dtype=np.float64).ravel(), dtype=wp.float64, device=dev
        )
        self._fold_map_dev = wp.array(np.ascontiguousarray(fold_map, dtype=np.int32).ravel(), dtype=wp.int32, device=dev)
        self._inv_sector_shape_vol_host = inv_sector_shape_vol
        self._plasma_geom_vol_host = plasma_geom_vol

    def _init_modal_device_buffers(self) -> None:
        assert wp is not None
        dev = self.device
        m_size = self.n_modes * self.n_nodes
        c_size = self.n_comp * self.n_nodes

        self.q_e_cos_dev = wp.zeros(m_size, dtype=wp.float64, device=dev)
        self.q_e_sin_dev = wp.zeros(m_size, dtype=wp.float64, device=dev)
        self.q_i_cos_dev = wp.zeros(m_size, dtype=wp.float64, device=dev)
        self.q_i_sin_dev = wp.zeros(m_size, dtype=wp.float64, device=dev)
        self.rho_cos_dev = wp.zeros(m_size, dtype=wp.float64, device=dev)
        self.rho_sin_dev = wp.zeros(m_size, dtype=wp.float64, device=dev)
        self.rho_e_cos_dev = wp.zeros(m_size, dtype=wp.float64, device=dev)
        self.rho_e_sin_dev = wp.zeros(m_size, dtype=wp.float64, device=dev)
        self.e_vt_moment_dev = wp.zeros(self.n_nodes, dtype=wp.float64, device=dev)
        self.surf_q_cos_dev = wp.zeros(m_size, dtype=wp.float64, device=dev)
        self.surf_q_sin_dev = wp.zeros(m_size, dtype=wp.float64, device=dev)

        self.phi_cos_dev = wp.zeros(m_size, dtype=wp.float64, device=dev)
        self.phi_sin_dev = wp.zeros(m_size, dtype=wp.float64, device=dev)
        self.e_r_cos_dev = wp.zeros(m_size, dtype=wp.float64, device=dev)
        self.e_r_sin_dev = wp.zeros(m_size, dtype=wp.float64, device=dev)
        self.e_theta_cos_dev = wp.zeros(m_size, dtype=wp.float64, device=dev)
        self.e_theta_sin_dev = wp.zeros(m_size, dtype=wp.float64, device=dev)
        self.e_z_cos_dev = wp.zeros(m_size, dtype=wp.float64, device=dev)
        self.e_z_sin_dev = wp.zeros(m_size, dtype=wp.float64, device=dev)

        # GPU batched PCG workspace
        self._pcg_rhs_dev = wp.zeros(c_size, dtype=wp.float64, device=dev)
        self._pcg_x_dev = wp.zeros(c_size, dtype=wp.float64, device=dev)
        self._pcg_r_dev = wp.zeros(c_size, dtype=wp.float64, device=dev)
        self._pcg_z_dev = wp.zeros(c_size, dtype=wp.float64, device=dev)
        self._pcg_p_dev = wp.zeros(c_size, dtype=wp.float64, device=dev)
        self._pcg_Ap_dev = wp.zeros(c_size, dtype=wp.float64, device=dev)
        self._pcg_rz_dev = wp.zeros(self.n_comp, dtype=wp.float64, device=dev)
        self._pcg_rz_new_dev = wp.zeros(self.n_comp, dtype=wp.float64, device=dev)
        self._pcg_pAp_dev = wp.zeros(self.n_comp, dtype=wp.float64, device=dev)
        self._pcg_alpha_dev = wp.zeros(self.n_comp, dtype=wp.float64, device=dev)
        self._pcg_beta_dev = wp.zeros(self.n_comp, dtype=wp.float64, device=dev)
        self._pcg_rhs_norm2_dev = wp.zeros(self.n_comp, dtype=wp.float64, device=dev)
        self._pcg_res_norm2_dev = wp.zeros(self.n_comp, dtype=wp.float64, device=dev)

        # Boundary absorption counters & RNG seed on device
        self._abs_e_dev = wp.zeros(4, dtype=wp.int32, device=dev)
        self._abs_i_dev = wp.zeros(4, dtype=wp.int32, device=dev)
        self._seed_e_dev = wp.array(np.array([int(self.config.seed) & 0x7FFFFFFF], dtype=np.int32), dtype=wp.int32, device=dev)
        self._seed_i_dev = wp.array(np.array([(int(self.config.seed) ^ 0x5A5A5A5A) & 0x7FFFFFFF], dtype=np.int32), dtype=wp.int32, device=dev)

    @property
    def graph_captured(self) -> bool:
        return self._step_graph is not None

    def set_magnetic_field(
        self,
        b_r_t: np.ndarray,
        b_z_t: np.ndarray,
        b_theta_t: np.ndarray | None = None,
    ) -> None:
        """Update axisymmetric ``(B_r, B_theta, B_z)`` in-place via ``wp.copy`` (graph-safe)."""

        assert wp is not None
        br = np.asarray(b_r_t, dtype=np.float64)
        bz = np.asarray(b_z_t, dtype=np.float64)
        bt = np.zeros(self.node_shape, dtype=np.float64) if b_theta_t is None else np.asarray(b_theta_t, dtype=np.float64)
        for name, arr in (("b_r_t", br), ("b_z_t", bz), ("b_theta_t", bt)):
            if arr.shape != self.node_shape or not np.isfinite(arr).all():
                raise PIC2DValidationError(f"{name} must be finite with shape {self.node_shape}")
        self._b_r_host = np.ascontiguousarray(br, dtype=np.float64).copy()
        self._b_theta_host = np.ascontiguousarray(bt, dtype=np.float64).copy()
        self._b_z_host = np.ascontiguousarray(bz, dtype=np.float64).copy()
        wp.copy(self.b_r_dev, wp.array(self._b_r_host.ravel(), dtype=wp.float64, device=self.device))
        wp.copy(self.b_theta_dev, wp.array(self._b_theta_host.ravel(), dtype=wp.float64, device=self.device))
        wp.copy(self.b_z_dev, wp.array(self._b_z_host.ravel(), dtype=wp.float64, device=self.device))

    def set_boundary_potentials(
        self,
        potentials: BoundaryPotentials | None = None,
        *,
        boundary_phi_cos: np.ndarray | None = None,
        boundary_phi_sin: np.ndarray | None = None,
    ) -> None:
        """Update Dirichlet modal boundary potentials in-place via ``wp.copy`` (graph-safe)."""

        assert wp is not None
        if potentials is not None and (boundary_phi_cos is not None or boundary_phi_sin is not None):
            raise PIC2DValidationError(
                "specify at most one of potentials or boundary_phi_cos/boundary_phi_sin"
            )
        bc_c = np.zeros(self.modal_shape, dtype=np.float64)
        bc_s = np.zeros(self.modal_shape, dtype=np.float64)
        if potentials is not None:
            bc_2d = boundary_potential_array(self.masks, potentials)
            bc_c[0] = np.where(self.dirichlet_mask, bc_2d, 0.0)
        if boundary_phi_cos is not None:
            arr_c = np.asarray(boundary_phi_cos, dtype=np.float64)
            if arr_c.shape != self.modal_shape or not np.isfinite(arr_c).all():
                raise PIC2DValidationError(f"boundary_phi_cos must be finite with shape {self.modal_shape}")
            bc_c = np.where(self.dirichlet_mask[None, :, :], arr_c, 0.0)
        if boundary_phi_sin is not None:
            arr_s = np.asarray(boundary_phi_sin, dtype=np.float64)
            if arr_s.shape != self.modal_shape or not np.isfinite(arr_s).all():
                raise PIC2DValidationError(f"boundary_phi_sin must be finite with shape {self.modal_shape}")
            bc_s = np.where(self.dirichlet_mask[None, :, :], arr_s, 0.0)
        bc_s[0, :, :] = 0.0
        if self.max_mode >= 1:
            bc_c[1:, self.masks.axis_node] = 0.0
            bc_s[1:, self.masks.axis_node] = 0.0

        self._potentials = potentials
        self._bc_cos_host = bc_c
        self._bc_sin_host = bc_s

        bc_comp = np.zeros((self.n_comp, self.n_nodes), dtype=np.float64)
        bc_comp[0] = bc_c[0].ravel()
        for m in range(1, self.n_modes):
            bc_comp[2 * m - 1] = bc_c[m].ravel()
            bc_comp[2 * m] = bc_s[m].ravel()
        wp.copy(self._bc_comp_dev, wp.array(np.ascontiguousarray(bc_comp).ravel(), dtype=wp.float64, device=self.device))

    def _upload_species(
        self,
        buf: _SpeciesBuffers,
        r: np.ndarray,
        theta: np.ndarray,
        z: np.ndarray,
        vr: np.ndarray,
        vt: np.ndarray,
        vz: np.ndarray,
        w: np.ndarray | None,
        alive: np.ndarray | None,
    ) -> _SpeciesBuffers:
        assert wp is not None
        r_a = np.ascontiguousarray(r, dtype=np.float64)
        th_a = np.ascontiguousarray(np.mod(np.asarray(theta, dtype=np.float64), self.theta_span_rad), dtype=np.float64)
        th_a = np.where(th_a >= self.theta_span_rad, 0.0, th_a)
        z_a = np.ascontiguousarray(z, dtype=np.float64)
        vr_a = np.ascontiguousarray(vr, dtype=np.float64)
        vt_a = np.ascontiguousarray(vt, dtype=np.float64)
        vz_a = np.ascontiguousarray(vz, dtype=np.float64)
        n = int(r_a.shape[0])
        for name, arr in (("r", r_a), ("theta", th_a), ("z", z_a), ("vr", vr_a), ("vt", vt_a), ("vz", vz_a)):
            if arr.ndim != 1 or arr.shape[0] != n or not np.isfinite(arr).all():
                raise PIC2DValidationError(f"{name} must be finite 1-D array of length {n}")
        w_a = np.ones(n, dtype=np.float64) if w is None else np.ascontiguousarray(w, dtype=np.float64)
        al_a = np.ones(n, dtype=np.int32) if alive is None else np.ascontiguousarray(alive, dtype=np.int32)
        if w_a.shape != (n,) or not np.isfinite(w_a).all():
            raise PIC2DValidationError(f"w must be finite 1-D array of length {n}")
        if al_a.shape != (n,):
            raise PIC2DValidationError(f"alive must be 1-D int32 array of length {n}")

        if n == buf.count and n > 0:
            # In-place copy preserves device pointers for captured CUDA graphs
            wp.copy(buf.r, wp.array(r_a, dtype=wp.float64, device=self.device))
            wp.copy(buf.theta, wp.array(th_a, dtype=wp.float64, device=self.device))
            wp.copy(buf.z, wp.array(z_a, dtype=wp.float64, device=self.device))
            wp.copy(buf.vr, wp.array(vr_a, dtype=wp.float64, device=self.device))
            wp.copy(buf.vt, wp.array(vt_a, dtype=wp.float64, device=self.device))
            wp.copy(buf.vz, wp.array(vz_a, dtype=wp.float64, device=self.device))
            wp.copy(buf.w, wp.array(w_a, dtype=wp.float64, device=self.device))
            wp.copy(buf.alive, wp.array(al_a, dtype=wp.int32, device=self.device))
            return buf

        new_buf = _SpeciesBuffers(n, self.device)
        if n > 0:
            wp.copy(new_buf.r, wp.array(r_a, dtype=wp.float64, device=self.device))
            wp.copy(new_buf.theta, wp.array(th_a, dtype=wp.float64, device=self.device))
            wp.copy(new_buf.z, wp.array(z_a, dtype=wp.float64, device=self.device))
            wp.copy(new_buf.vr, wp.array(vr_a, dtype=wp.float64, device=self.device))
            wp.copy(new_buf.vt, wp.array(vt_a, dtype=wp.float64, device=self.device))
            wp.copy(new_buf.vz, wp.array(vz_a, dtype=wp.float64, device=self.device))
            wp.copy(new_buf.w, wp.array(w_a, dtype=wp.float64, device=self.device))
            wp.copy(new_buf.alive, wp.array(al_a, dtype=wp.int32, device=self.device))
        self._step_graph = None
        return new_buf

    def load_particles(
        self,
        e_r: np.ndarray,
        e_theta: np.ndarray,
        e_z: np.ndarray,
        e_vr: np.ndarray,
        e_vt: np.ndarray,
        e_vz: np.ndarray,
        *,
        e_w: np.ndarray | None = None,
        e_alive: np.ndarray | None = None,
        i_r: np.ndarray | None = None,
        i_theta: np.ndarray | None = None,
        i_z: np.ndarray | None = None,
        i_vr: np.ndarray | None = None,
        i_vt: np.ndarray | None = None,
        i_vz: np.ndarray | None = None,
        i_w: np.ndarray | None = None,
        i_alive: np.ndarray | None = None,
    ) -> None:
        """Upload 3D3V electron and optional ion particle states to GPU/CPU Warp arrays."""

        self._e_buf = self._upload_species(
            self._e_buf, e_r, e_theta, e_z, e_vr, e_vt, e_vz, e_w, e_alive
        )
        if i_r is not None:
            if any(x is None for x in (i_theta, i_z, i_vr, i_vt, i_vz)):
                raise PIC2DValidationError("when i_r is provided, all ion phase-space arrays must be given")
            assert i_theta is not None and i_z is not None and i_vr is not None and i_vt is not None and i_vz is not None
            self._i_buf = self._upload_species(
                self._i_buf, i_r, i_theta, i_z, i_vr, i_vt, i_vz, i_w, i_alive
            )
        else:
            empty = np.zeros(0, dtype=np.float64)
            self._i_buf = self._upload_species(
                self._i_buf, empty, empty, empty, empty, empty, empty, None, None
            )
        self.surf_q_cos_dev.zero_()
        self.surf_q_sin_dev.zero_()
        self._prev_phi_cos = None
        self._prev_phi_sin = None
        self._phase_delta_sum.fill(0.0)
        self._phase_time_sum = 0.0
        self._last_diag_time_s = None

    def load_particle_arrays(
        self,
        electrons: ParticleArrays,
        electron_theta_rad: np.ndarray,
        ions: ParticleArrays | None = None,
        ion_theta_rad: np.ndarray | None = None,
    ) -> None:
        """Convenience wrapper accepting :class:`ParticleArrays` + azimuthal angles."""

        if ions is None:
            self.load_particles(
                electrons.r_m,
                electron_theta_rad,
                electrons.z_m,
                electrons.vr_m_per_s,
                electrons.vt_m_per_s,
                electrons.vz_m_per_s,
                e_w=electrons.weight_mult,
            )
        else:
            if ion_theta_rad is None:
                raise PIC2DValidationError("ion_theta_rad is required when ions are provided")
            self.load_particles(
                electrons.r_m,
                electron_theta_rad,
                electrons.z_m,
                electrons.vr_m_per_s,
                electrons.vt_m_per_s,
                electrons.vz_m_per_s,
                e_w=electrons.weight_mult,
                i_r=ions.r_m,
                i_theta=ion_theta_rad,
                i_z=ions.z_m,
                i_vr=ions.vr_m_per_s,
                i_vt=ions.vt_m_per_s,
                i_vz=ions.vz_m_per_s,
                i_w=ions.weight_mult,
            )

    def get_particles(self, species: Literal["electrons", "ions"] = "electrons") -> dict[str, np.ndarray]:
        """Download particle state dictionary ``(r, theta, z, vr, vt, vz, w, alive)`` from device."""

        buf = self._e_buf if species == "electrons" else self._i_buf
        n = buf.count
        if n == 0:
            empty = np.zeros(0, dtype=np.float64)
            return {
                "r": empty,
                "theta": empty.copy(),
                "z": empty.copy(),
                "vr": empty.copy(),
                "vt": empty.copy(),
                "vz": empty.copy(),
                "w": empty.copy(),
                "alive": np.zeros(0, dtype=np.int32),
            }
        return {
            "r": buf.r.numpy()[:n].copy(),
            "theta": buf.theta.numpy()[:n].copy(),
            "z": buf.z.numpy()[:n].copy(),
            "vr": buf.vr.numpy()[:n].copy(),
            "vt": buf.vt.numpy()[:n].copy(),
            "vz": buf.vz.numpy()[:n].copy(),
            "w": buf.w.numpy()[:n].copy(),
            "alive": buf.alive.numpy()[:n].copy(),
        }

    # -------------------------------------------------- Device Pipeline Launchers

    def _launch_deposit(self) -> None:
        assert wp is not None
        dev = self.device
        m_size = self.n_modes * self.n_nodes

        wp.launch(_zero_f64_kernel, dim=m_size, inputs=[self.q_e_cos_dev, m_size], device=dev)
        wp.launch(_zero_f64_kernel, dim=m_size, inputs=[self.q_e_sin_dev, m_size], device=dev)
        wp.launch(_zero_f64_kernel, dim=m_size, inputs=[self.q_i_cos_dev, m_size], device=dev)
        wp.launch(_zero_f64_kernel, dim=m_size, inputs=[self.q_i_sin_dev, m_size], device=dev)
        wp.launch(_zero_f64_kernel, dim=self.n_nodes, inputs=[self.e_vt_moment_dev, self.n_nodes], device=dev)

        dr = float(self.grid.dr_m)
        dz = float(self.grid.dz_m)
        z_min = float(self.grid.geometry.z_min_m)

        for buf, q_macro, q_c, q_s, dep_vt in (
            (self._e_buf, float(self.electron.charge_c * self.electron.macro_weight), self.q_e_cos_dev, self.q_e_sin_dev, 1),
            (self._i_buf, float(self.ion.charge_c * self.ion.macro_weight), self.q_i_cos_dev, self.q_i_sin_dev, 0),
        ):
            if buf.count <= 0:
                continue
            if self.config.shape_order == 1:
                wp.launch(
                    deposit_spectral_cic_kernel,
                    dim=buf.count,
                    inputs=[
                        buf.r, buf.theta, buf.z, buf.vt, buf.w, buf.alive,
                        buf.count, q_macro, dr, dz, z_min, self.nr, self.nz,
                        self.max_mode, self.inv_sector, dep_vt,
                        q_c, q_s, self.e_vt_moment_dev,
                    ],
                    device=dev,
                )
            else:
                wp.launch(
                    deposit_spectral_tsc_kernel,
                    dim=buf.count,
                    inputs=[
                        buf.r, buf.theta, buf.z, buf.vt, buf.w, buf.alive,
                        buf.count, q_macro, dr, dz, z_min, self.nr, self.nz,
                        self.max_mode, self.inv_sector, dep_vt, self._fold_map_dev,
                        q_c, q_s, self.e_vt_moment_dev,
                    ],
                    device=dev,
                )

        wp.launch(
            charge_to_rho_modal_kernel,
            dim=m_size,
            inputs=[
                self.q_e_cos_dev, self.q_e_sin_dev, self.q_i_cos_dev, self.q_i_sin_dev,
                self._inv_sector_shape_vol_dev, self.n_modes, self.n_nodes,
                self.rho_cos_dev, self.rho_sin_dev, self.rho_e_cos_dev, self.rho_e_sin_dev,
            ],
            device=dev,
        )

    def _launch_gpu_pcg_poisson(self, *, fixed_iters: int | None = None) -> None:
        assert wp is not None
        dev = self.device
        c_size = self.n_comp * self.n_nodes
        n_iters = self._pcg_iters if fixed_iters is None else int(fixed_iters)

        wp.launch(
            modal_pcg_init_scalars_kernel,
            dim=self.n_comp,
            inputs=[
                self._pcg_rz_dev, self._pcg_rz_new_dev, self._pcg_pAp_dev,
                self._pcg_rhs_norm2_dev, self._pcg_res_norm2_dev,
                self._pcg_alpha_dev, self._pcg_beta_dev, self.n_comp,
            ],
            device=dev,
        )
        wp.launch(
            modal_pcg_assemble_rhs_kernel,
            dim=c_size,
            inputs=[
                self.rho_cos_dev, self.rho_sin_dev,
                self.surf_q_cos_dev, self.surf_q_sin_dev,
                self._bc_comp_dev, self._plasma_geom_vol_dev,
                self._diag_dev, self._mass_dev, self._inv_diag_dev,
                self._cond_r_dev, self._cond_z_dev, self._unknown_dev,
                self.nr, self.nz, self.n_nodes, self.n_comp, self.inv_sector,
                self._pcg_rhs_dev, self._pcg_x_dev, self._pcg_r_dev,
                self._pcg_z_dev, self._pcg_p_dev, self._pcg_rz_dev,
                self._pcg_rhs_norm2_dev,
            ],
            device=dev,
        )

        for _ in range(n_iters):
            wp.launch(
                modal_pcg_matvec_dot_kernel,
                dim=c_size,
                inputs=[
                    self._pcg_p_dev, self._diag_dev, self._mass_dev,
                    self._cond_r_dev, self._cond_z_dev, self._unknown_dev,
                    self.nr, self.nz, self.n_nodes, self.n_comp,
                    self._pcg_Ap_dev, self._pcg_pAp_dev,
                ],
                device=dev,
            )
            wp.launch(
                modal_pcg_alpha_kernel,
                dim=self.n_comp,
                inputs=[self._pcg_rz_dev, self._pcg_pAp_dev, self.n_comp, self._pcg_alpha_dev, self._pcg_rz_new_dev],
                device=dev,
            )
            wp.launch(
                modal_pcg_update_kernel,
                dim=c_size,
                inputs=[
                    self._pcg_alpha_dev, self._pcg_p_dev, self._pcg_Ap_dev,
                    self._inv_diag_dev, self._unknown_dev, self.n_nodes, self.n_comp,
                    self._pcg_x_dev, self._pcg_r_dev, self._pcg_z_dev, self._pcg_rz_new_dev,
                ],
                device=dev,
            )
            wp.launch(
                modal_pcg_beta_kernel,
                dim=self.n_comp,
                inputs=[self._pcg_rz_dev, self._pcg_rz_new_dev, self.n_comp, self._pcg_beta_dev],
                device=dev,
            )
            wp.launch(
                modal_pcg_direction_kernel,
                dim=c_size,
                inputs=[
                    self._pcg_beta_dev, self._pcg_z_dev, self._unknown_dev,
                    self.n_nodes, self.n_comp, self._pcg_p_dev,
                ],
                device=dev,
            )

        wp.launch(
            modal_pcg_finalize_kernel,
            dim=c_size,
            inputs=[
                self._pcg_x_dev, self._bc_comp_dev, self._pcg_rhs_dev,
                self._diag_dev, self._mass_dev, self._cond_r_dev, self._cond_z_dev,
                self._unknown_dev, self.nr, self.nz, self.n_nodes, self.n_comp,
                self.phi_cos_dev, self.phi_sin_dev, self._pcg_res_norm2_dev,
            ],
            device=dev,
        )

    def _launch_compute_efield(self) -> None:
        assert wp is not None
        m_size = self.n_modes * self.n_nodes
        wp.launch(
            modal_compute_efield_kernel,
            dim=m_size,
            inputs=[
                self.phi_cos_dev, self.phi_sin_dev, self._plasma_node_dev, self._r_nodes_dev,
                float(self.grid.dr_m), float(self.grid.dz_m),
                self.nr, self.nz, self.n_modes, self.inv_sector,
                self.e_r_cos_dev, self.e_r_sin_dev,
                self.e_theta_cos_dev, self.e_theta_sin_dev,
                self.e_z_cos_dev, self.e_z_sin_dev,
            ],
            device=self.device,
        )

    def _launch_push(self, *, push_ions: bool) -> None:
        assert wp is not None
        dev = self.device
        wp.launch(_zero_i32_kernel, dim=4, inputs=[self._abs_e_dev, 4], device=dev)
        wp.launch(_zero_i32_kernel, dim=4, inputs=[self._abs_i_dev, 4], device=dev)

        gather_mode = 0 if self.config.field_gather == "nodal" else 1
        rel_flag = 1 if self.config.relativistic else 0
        b_mode = 1 if self.config.boundary_mode == "reflecting" else 0
        diel_flag = 1 if self.config.dielectric_wall_charging else 0
        rep_flag = 1 if self.config.cathode_replenish else 0
        dr = float(self.grid.dr_m)
        dz = float(self.grid.dz_m)
        z_min = float(self.grid.geometry.z_min_m)
        z_max = float(self.grid.geometry.domain_z_max_m)
        z_len = max(z_max - z_min, dz)
        ioniz_z_min = z_min + self.config.ionization_z_frac_min * z_len
        ioniz_z_max = z_min + self.config.ionization_z_frac_max * z_len
        v_th_e_rep = sqrt(EV_J * self.config.replenish_te_ev / float(self.electron.mass_kg))
        v_th_i_rep = sqrt(EV_J * self.config.replenish_ti_ev / float(self.ion.mass_kg))
        mcc_p_e = float(1.0 - np.exp(-self.config.mcc_collision_freq_hz * self.config.dt_s)) if self.config.mcc_collision_freq_hz > 0.0 else 0.0

        if self._e_buf.count > 0:
            wp.launch(_increment_seed_kernel, dim=1, inputs=[self._seed_e_dev], device=dev)
            wp.launch(
                push_boris_3d_kernel,
                dim=self._e_buf.count,
                inputs=[
                    self._e_buf.r, self._e_buf.theta, self._e_buf.z,
                    self._e_buf.vr, self._e_buf.vt, self._e_buf.vz,
                    self._e_buf.w, self._e_buf.alive, self._e_buf.count,
                    float(self.electron.charge_c), float(self.electron.mass_kg),
                    float(self.electron.charge_c * self.electron.macro_weight),
                    float(self.config.dt_s), dr, dz, z_min, z_max, self.nr, self.nz,
                    self.max_mode, self.theta_span_rad, self.inv_sector,
                    int(self.config.shape_order), gather_mode, rel_flag, b_mode, diel_flag,
                    rep_flag, v_th_e_rep, ioniz_z_min, ioniz_z_max,
                    mcc_p_e, self._seed_e_dev, self._fold_map_dev,
                    self._plasma_cell_dev, self._wall_node_dev, self._wall_r_cell_dev,
                    self.phi_cos_dev, self.phi_sin_dev,
                    self.e_r_cos_dev, self.e_r_sin_dev, self.e_z_cos_dev, self.e_z_sin_dev,
                    self.b_r_dev, self.b_theta_dev, self.b_z_dev,
                    self._abs_e_dev, self.surf_q_cos_dev, self.surf_q_sin_dev,
                ],
                device=dev,
            )

        if push_ions and self._i_buf.count > 0:
            wp.launch(_increment_seed_kernel, dim=1, inputs=[self._seed_i_dev], device=dev)
            ion_dt = float(self.config.dt_s * self.config.ion_subcycle)
            wp.launch(
                push_boris_3d_kernel,
                dim=self._i_buf.count,
                inputs=[
                    self._i_buf.r, self._i_buf.theta, self._i_buf.z,
                    self._i_buf.vr, self._i_buf.vt, self._i_buf.vz,
                    self._i_buf.w, self._i_buf.alive, self._i_buf.count,
                    float(self.ion.charge_c), float(self.ion.mass_kg),
                    float(self.ion.charge_c * self.ion.macro_weight),
                    ion_dt, dr, dz, z_min, z_max, self.nr, self.nz,
                    self.max_mode, self.theta_span_rad, self.inv_sector,
                    int(self.config.shape_order), gather_mode, rel_flag, b_mode, diel_flag,
                    rep_flag, v_th_i_rep, ioniz_z_min, ioniz_z_max,
                    0.0, self._seed_i_dev, self._fold_map_dev,
                    self._plasma_cell_dev, self._wall_node_dev, self._wall_r_cell_dev,
                    self.phi_cos_dev, self.phi_sin_dev,
                    self.e_r_cos_dev, self.e_r_sin_dev, self.e_z_cos_dev, self.e_z_sin_dev,
                    self.b_r_dev, self.b_theta_dev, self.b_z_dev,
                    self._abs_i_dev, self.surf_q_cos_dev, self.surf_q_sin_dev,
                ],
                device=dev,
            )

    def _solve_direct_poisson(self) -> float:
        assert wp is not None
        rho_c = self.rho_cos_dev.numpy().reshape(self.modal_shape)
        rho_s = self.rho_sin_dev.numpy().reshape(self.modal_shape)
        extra_c: np.ndarray | None = None
        extra_s: np.ndarray | None = None
        if self.config.dielectric_wall_charging:
            extra_c = self.surf_q_cos_dev.numpy().reshape(self.modal_shape) * self.inv_sector
            extra_s = self.surf_q_sin_dev.numpy().reshape(self.modal_shape) * self.inv_sector

        if self._potentials is not None:
            res = self.poisson_3d.solve_modal_coefficients(
                rho_c,
                rho_s,
                potentials=self._potentials,
                extra_source_cos=extra_c,
                extra_source_sin=extra_s,
            )
        else:
            res = self.poisson_3d.solve_modal_coefficients(
                rho_c,
                rho_s,
                boundary_phi_cos=self._bc_cos_host,
                boundary_phi_sin=self._bc_sin_host,
                extra_source_cos=extra_c,
                extra_source_sin=extra_s,
            )

        wp.copy(self.phi_cos_dev, wp.array(np.ascontiguousarray(res.phi_cos).ravel(), dtype=wp.float64, device=self.device))
        wp.copy(self.phi_sin_dev, wp.array(np.ascontiguousarray(res.phi_sin).ravel(), dtype=wp.float64, device=self.device))
        wp.copy(self.e_r_cos_dev, wp.array(np.ascontiguousarray(res.e_r_cos).ravel(), dtype=wp.float64, device=self.device))
        wp.copy(self.e_r_sin_dev, wp.array(np.ascontiguousarray(res.e_r_sin).ravel(), dtype=wp.float64, device=self.device))
        wp.copy(self.e_theta_cos_dev, wp.array(np.ascontiguousarray(res.e_theta_cos).ravel(), dtype=wp.float64, device=self.device))
        wp.copy(self.e_theta_sin_dev, wp.array(np.ascontiguousarray(res.e_theta_sin).ravel(), dtype=wp.float64, device=self.device))
        wp.copy(self.e_z_cos_dev, wp.array(np.ascontiguousarray(res.e_z_cos).ravel(), dtype=wp.float64, device=self.device))
        wp.copy(self.e_z_sin_dev, wp.array(np.ascontiguousarray(res.e_z_sin).ravel(), dtype=wp.float64, device=self.device))
        return res.max_mode_residual_l2

    def _verify_gpu_pcg_residual(self) -> float:
        res2 = self._pcg_res_norm2_dev.numpy()
        rhs2 = self._pcg_rhs_norm2_dev.numpy()
        max_res = 0.0
        for c in range(self.n_comp):
            rn = sqrt(max(float(res2[c]), 0.0))
            bn = sqrt(max(float(rhs2[c]), 0.0))
            max_res = max(max_res, rn)
            tol = self.config.poisson_relative_tolerance * max(bn, 1.0e-30)
            if not isfinite(rn) or (bn > 0.0 and rn > tol):
                m = 0 if c == 0 else (c + 1) // 2
                raise PIC2DConvergenceError(
                    f"WarpAzimuthal3DEngine GPU PCG mode m={m} failed residual contract: "
                    f"residual={rn:.3e} > tol={tol:.3e} (iters={self._pcg_iters})"
                )
        return max_res

    # -------------------------------------------------- Public Standalone Stage Methods

    def deposit_modal_charge(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run GPU spectral-azimuthal charge deposition and return ``(rho_cos, rho_sin, rho_e_cos, rho_e_sin)``."""

        self._launch_deposit()
        return (
            self.rho_cos_dev.numpy().reshape(self.modal_shape).copy(),
            self.rho_sin_dev.numpy().reshape(self.modal_shape).copy(),
            self.rho_e_cos_dev.numpy().reshape(self.modal_shape).copy(),
            self.rho_e_sin_dev.numpy().reshape(self.modal_shape).copy(),
        )

    def solve_modal_poisson(
        self,
        rho_cos: np.ndarray | None = None,
        rho_sin: np.ndarray | None = None,
    ) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float
    ]:
        """Solve per-mode cylindrical Poisson (using provided modal ``rho`` or current deposited ``rho``)."""

        assert wp is not None
        if rho_cos is not None or rho_sin is not None:
            if rho_cos is None or rho_sin is None:
                raise PIC2DValidationError("provide both rho_cos and rho_sin, or neither")
            rc = np.asarray(rho_cos, dtype=np.float64)
            rs = np.asarray(rho_sin, dtype=np.float64)
            if rc.shape != self.modal_shape or rs.shape != self.modal_shape:
                raise PIC2DValidationError(f"rho_cos and rho_sin must have shape {self.modal_shape}")
            wp.copy(self.rho_cos_dev, wp.array(np.ascontiguousarray(rc).ravel(), dtype=wp.float64, device=self.device))
            wp.copy(self.rho_sin_dev, wp.array(np.ascontiguousarray(rs).ravel(), dtype=wp.float64, device=self.device))

        if self.resolved_poisson_solver == "direct":
            max_res = self._solve_direct_poisson()
        else:
            self._launch_gpu_pcg_poisson()
            max_res = self._verify_gpu_pcg_residual()
            self._launch_compute_efield()

        self._last_max_res = max_res
        return (
            self.phi_cos_dev.numpy().reshape(self.modal_shape).copy(),
            self.phi_sin_dev.numpy().reshape(self.modal_shape).copy(),
            self.e_r_cos_dev.numpy().reshape(self.modal_shape).copy(),
            self.e_r_sin_dev.numpy().reshape(self.modal_shape).copy(),
            self.e_theta_cos_dev.numpy().reshape(self.modal_shape).copy(),
            self.e_theta_sin_dev.numpy().reshape(self.modal_shape).copy(),
            self.e_z_cos_dev.numpy().reshape(self.modal_shape).copy(),
            self.e_z_sin_dev.numpy().reshape(self.modal_shape).copy(),
            max_res,
        )

    def gather_electric_field(
        self,
        r_m: np.ndarray,
        theta_rad: np.ndarray,
        z_m: np.ndarray,
        *,
        phi_cos: np.ndarray | None = None,
        phi_sin: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate exact 3D ``(E_r, E_theta, E_z)`` at query ``(r, theta, z)`` on GPU."""

        assert wp is not None
        r_a = np.ascontiguousarray(r_m, dtype=np.float64)
        th_a = np.ascontiguousarray(theta_rad, dtype=np.float64)
        z_a = np.ascontiguousarray(z_m, dtype=np.float64)
        n = int(r_a.shape[0])
        if r_a.ndim != 1 or th_a.shape != (n,) or z_a.shape != (n,):
            raise PIC2DValidationError("r_m, theta_rad, z_m must be 1-D arrays of equal length")
        if n == 0:
            empty = np.zeros(0, dtype=np.float64)
            return empty, empty.copy(), empty.copy()

        if phi_cos is not None or phi_sin is not None:
            if phi_cos is None or phi_sin is None:
                raise PIC2DValidationError("provide both phi_cos and phi_sin, or neither")
            pc = np.asarray(phi_cos, dtype=np.float64)
            ps = np.asarray(phi_sin, dtype=np.float64)
            if pc.shape != self.modal_shape or ps.shape != self.modal_shape:
                raise PIC2DValidationError(f"phi_cos and phi_sin must have shape {self.modal_shape}")
            wp.copy(self.phi_cos_dev, wp.array(np.ascontiguousarray(pc).ravel(), dtype=wp.float64, device=self.device))
            wp.copy(self.phi_sin_dev, wp.array(np.ascontiguousarray(ps).ravel(), dtype=wp.float64, device=self.device))
            self._launch_compute_efield()

        dev = self.device
        r_dev = wp.array(r_a, dtype=wp.float64, device=dev)
        th_dev = wp.array(th_a, dtype=wp.float64, device=dev)
        z_dev = wp.array(z_a, dtype=wp.float64, device=dev)
        out_er = wp.zeros(n, dtype=wp.float64, device=dev)
        out_et = wp.zeros(n, dtype=wp.float64, device=dev)
        out_ez = wp.zeros(n, dtype=wp.float64, device=dev)
        gather_mode = 0 if self.config.field_gather == "nodal" else 1

        wp.launch(
            gather_spectral_efield_kernel,
            dim=n,
            inputs=[
                r_dev, th_dev, z_dev, n,
                float(self.grid.dr_m), float(self.grid.dz_m), float(self.grid.geometry.z_min_m),
                self.nr, self.nz, self.max_mode, self.inv_sector,
                int(self.config.shape_order), gather_mode, self._fold_map_dev,
                self.phi_cos_dev, self.phi_sin_dev,
                self.e_r_cos_dev, self.e_r_sin_dev, self.e_z_cos_dev, self.e_z_sin_dev,
                out_er, out_et, out_ez,
            ],
            device=dev,
        )
        return out_er.numpy().copy(), out_et.numpy().copy(), out_ez.numpy().copy()

    # -------------------------------------------------- CUDA Graph Capture & Stepping

    def capture_step_graph(self) -> None:
        """Capture one complete 3D3V spectral PIC step into a CUDA Graph (zero host sync)."""

        assert wp is not None
        if not self.is_cuda:
            raise PIC2DDeviceError("CUDA graph capture requires a CUDA device")
        if self.resolved_poisson_solver != "gpu_pcg":
            raise PIC2DValidationError("CUDA graph capture requires poisson_solver='gpu_pcg'")
        if self.config.ion_subcycle != 1:
            raise PIC2DValidationError("CUDA graph capture requires ion_subcycle=1")

        # Warm up kernels so Warp finishes JIT compilation before entering ScopedCapture.
        wp.synchronize_device(self.device)
        self._launch_deposit()
        self._launch_gpu_pcg_poisson()
        self._launch_compute_efield()
        wp.synchronize_device(self.device)

        # Ensure push_boris_3d_kernel and micro-kernels are compiled before capture
        # (launch with n_part=0 / dim=1 does zero work on particles).
        wp.launch(_zero_i32_kernel, dim=4, inputs=[self._abs_e_dev, 4], device=self.device)
        wp.launch(_zero_i32_kernel, dim=4, inputs=[self._abs_i_dev, 4], device=self.device)
        wp.launch(_increment_seed_kernel, dim=1, inputs=[self._seed_e_dev], device=self.device)
        gather_mode = 0 if self.config.field_gather == "nodal" else 1
        rel_flag = 1 if self.config.relativistic else 0
        b_mode = 1 if self.config.boundary_mode == "reflecting" else 0
        diel_flag = 1 if self.config.dielectric_wall_charging else 0
        rep_flag = 1 if self.config.cathode_replenish else 0
        z_min_w = float(self.grid.geometry.z_min_m)
        z_max_w = float(self.grid.geometry.domain_z_max_m)
        z_len_w = max(z_max_w - z_min_w, float(self.grid.dz_m))
        wp.launch(
            push_boris_3d_kernel,
            dim=1,
            inputs=[
                self._e_buf.r, self._e_buf.theta, self._e_buf.z,
                self._e_buf.vr, self._e_buf.vt, self._e_buf.vz,
                self._e_buf.w, self._e_buf.alive, 0,
                float(self.electron.charge_c), float(self.electron.mass_kg),
                float(self.electron.charge_c * self.electron.macro_weight),
                float(self.config.dt_s), float(self.grid.dr_m), float(self.grid.dz_m),
                z_min_w, z_max_w,
                self.nr, self.nz, self.max_mode, self.theta_span_rad, self.inv_sector,
                int(self.config.shape_order), gather_mode, rel_flag, b_mode, diel_flag,
                rep_flag, 1.0e5, z_min_w + self.config.ionization_z_frac_min * z_len_w,
                z_min_w + self.config.ionization_z_frac_max * z_len_w,
                0.0, self._seed_e_dev, self._fold_map_dev,
                self._plasma_cell_dev, self._wall_node_dev, self._wall_r_cell_dev,
                self.phi_cos_dev, self.phi_sin_dev,
                self.e_r_cos_dev, self.e_r_sin_dev, self.e_z_cos_dev, self.e_z_sin_dev,
                self.b_r_dev, self.b_theta_dev, self.b_z_dev,
                self._abs_e_dev, self.surf_q_cos_dev, self.surf_q_sin_dev,
            ],
            device=self.device,
        )
        # Restore seed before capture so captured steps have the exact same RNG sequence as uncaptured steps
        wp.copy(
            self._seed_e_dev,
            wp.array(np.array([int(self.config.seed) & 0x7FFFFFFF], dtype=np.int32), dtype=wp.int32, device=self.device),
        )
        wp.synchronize_device(self.device)

        with wp.ScopedCapture(device=self.device) as capture:
            self._launch_deposit()
            self._launch_gpu_pcg_poisson()
            self._launch_compute_efield()
            self._launch_push(push_ions=True)
        self._step_graph = capture.graph
        if self.graph_capture_count > 0:
            self.graph_recapture_count += 1
        self.graph_capture_count += 1

    # -------------------------------------------------- First-Principles Diagnostics

    def compute_diagnostics(
        self,
        *,
        phi_cos: np.ndarray | None = None,
        phi_sin: np.ndarray | None = None,
        e_r_cos: np.ndarray | None = None,
        e_theta_cos: np.ndarray | None = None,
        e_theta_sin: np.ndarray | None = None,
        e_z_cos: np.ndarray | None = None,
        rho_e_cos: np.ndarray | None = None,
        rho_e_sin: np.ndarray | None = None,
        dt_elapsed_s: float = 0.0,
    ) -> AzimuthalTransportDiagnostics:
        """Compute self-consistent azimuthal spoke & emergent cross-field transport diagnostics.

        Computes directly from first principles with ZERO prescribed alpha:
        * Modal L2 power spectrum ``P_m(t)`` and exact Parseval field energies ``W_m(t)``;
        * Rotating spoke frequency ``f_spoke`` from modal complex inner-product phase advance;
        * Volume-weighted ``E_theta_rms`` and peak ``|E_theta|``;
        * Exact azimuthal wave-particle correlation ``<delta n_e * delta E_theta>_theta(r, z)``;
        * Emergent effective cross-field Bohm parameter ``alpha_eff(r, z)``, mobility
          ``mu_perp_eff(r, z)``, and effective Hall parameter ``1 / alpha_eff``.
        """

        pc = self.phi_cos_dev.numpy().reshape(self.modal_shape) if phi_cos is None else phi_cos
        ps = self.phi_sin_dev.numpy().reshape(self.modal_shape) if phi_sin is None else phi_sin
        erc = self.e_r_cos_dev.numpy().reshape(self.modal_shape) if e_r_cos is None else e_r_cos
        etc = self.e_theta_cos_dev.numpy().reshape(self.modal_shape) if e_theta_cos is None else e_theta_cos
        ets = self.e_theta_sin_dev.numpy().reshape(self.modal_shape) if e_theta_sin is None else e_theta_sin
        ezc = self.e_z_cos_dev.numpy().reshape(self.modal_shape) if e_z_cos is None else e_z_cos
        rec = self.rho_e_cos_dev.numpy().reshape(self.modal_shape) if rho_e_cos is None else rho_e_cos
        res = self.rho_e_sin_dev.numpy().reshape(self.modal_shape) if rho_e_sin is None else rho_e_sin

        plasma = self.masks.plasma_node
        geom_vol = self._plasma_geom_vol_host
        vol_tot = max(float(np.sum(geom_vol)), 1.0e-30)

        # 1. Modal L2 power P_m(t) and physical Parseval electrostatic energy W_m(t)
        mode_power = np.zeros(self.n_modes, dtype=np.float64)
        mode_power[0] = float(np.sum(pc[0] ** 2))
        for m in range(1, self.n_modes):
            mode_power[m] = 0.5 * float(np.sum(pc[m] ** 2 + ps[m] ** 2))

        mode_energies = self.poisson_3d.mode_energies_from_modal_potentials(pc, ps)
        w_tot = float(np.sum(mode_energies))
        if self.n_modes > 1 and float(np.max(mode_energies[1:])) > 0.0:
            dom_mode = int(np.argmax(mode_energies[1:])) + 1
            spoke_frac = float(np.sum(mode_energies[1:]) / w_tot) if w_tot > 0.0 else 0.0
        else:
            dom_mode = 0
            spoke_frac = 0.0

        # 2. Rotating spoke frequency from volume-weighted complex modal inner-product phase advance
        mode_freq = np.zeros(self.n_modes, dtype=np.float64)
        if self._prev_phi_cos is not None and self._prev_phi_sin is not None and dt_elapsed_s > 0.0:
            self._phase_time_sum += dt_elapsed_s
            for m in range(1, self.n_modes):
                c0 = self._prev_phi_cos[m]
                s0 = self._prev_phi_sin[m]
                c1 = pc[m]
                s1 = ps[m]
                re_ip = float(np.sum(geom_vol * (c0 * c1 + s0 * s1)))
                im_ip = float(np.sum(geom_vol * (c0 * s1 - s0 * c1)))
                if re_ip * re_ip + im_ip * im_ip > 1.0e-60:
                    dphi = float(np.arctan2(im_ip, re_ip))
                    self._phase_delta_sum[m] += dphi
                if self._phase_time_sum > 0.0:
                    mode_freq[m] = self._phase_delta_sum[m] / (_TWO_PI * self._phase_time_sum)
        self._prev_phi_cos = pc.copy()
        self._prev_phi_sin = ps.copy()
        spoke_freq = float(mode_freq[dom_mode]) if dom_mode >= 1 else 0.0

        # 3. Exact azimuthal RMS and peak amplitude of E_theta
        et_ms_2d = np.zeros(self.node_shape, dtype=np.float64)
        et_amp_2d = np.zeros(self.node_shape, dtype=np.float64)
        for m in range(1, self.n_modes):
            m_sq = etc[m] ** 2 + ets[m] ** 2
            et_ms_2d += 0.5 * m_sq
            et_amp_2d += np.sqrt(m_sq)
        e_theta_rms = sqrt(max(float(np.sum(geom_vol * et_ms_2d)) / vol_tot, 0.0))
        e_theta_max = float(np.max(et_amp_2d[plasma])) if np.any(plasma) else 0.0

        # 4. Exact first-principles fluctuation correlation <delta n_e * delta E_theta>_theta(r, z)
        # Electron number density modes: n_e = -rho_e / e
        inv_e = 1.0 / ELEMENTARY_CHARGE_C
        ne_0 = np.maximum(-rec[0] * inv_e, 0.0)
        ne_et_corr = np.zeros(self.node_shape, dtype=np.float64)
        for m in range(1, self.n_modes):
            ne_c_m = -rec[m] * inv_e
            ne_s_m = -res[m] * inv_e
            ne_et_corr += 0.5 * (ne_c_m * etc[m] + ne_s_m * ets[m])
        ne_et_corr[~plasma] = 0.0

        # 5. Emergent effective cross-field Bohm parameter alpha_eff(r, z) & mobility mu_perp_eff(r, z)
        # alpha_eff = |<delta n_e * delta E_theta>| / (n_e_0 * max(|B| * |v_{e,theta}|, |E_perp_0|, E_floor))
        b_mag = np.sqrt(self._b_r_host**2 + self._b_z_host**2)
        e_perp_0 = np.where(
            b_mag > 1.0e-12,
            np.abs(erc[0] * self._b_z_host - ezc[0] * self._b_r_host) / np.maximum(b_mag, 1.0e-12),
            0.0,
        )
        # Local azimuthally-averaged electron drift speed |v_{e,theta,0}| from deposited vt moment
        vt_mom = self.e_vt_moment_dev.numpy().reshape(self.node_shape)
        w_sum_0 = np.maximum(-self.q_e_cos_dev.numpy().reshape(self.modal_shape)[0] / (ELEMENTARY_CHARGE_C * self.config.macro_weight), 0.0)
        vt_mean_0 = np.where(w_sum_0 > 0.0, vt_mom / np.where(w_sum_0 > 0.0, w_sum_0, 1.0), 0.0)

        e_ref = np.maximum(np.maximum(b_mag * np.abs(vt_mean_0), e_perp_0), np.maximum(np.sqrt(et_ms_2d), 1.0e-6))
        valid = plasma & (ne_0 > 0.0) & (b_mag > 1.0e-9)
        alpha_eff_2d = np.zeros(self.node_shape, dtype=np.float64)
        alpha_eff_2d[valid] = np.abs(ne_et_corr[valid]) / (ne_0[valid] * e_ref[valid])

        mu_perp_eff_2d = np.zeros(self.node_shape, dtype=np.float64)
        mu_perp_eff_2d[valid] = alpha_eff_2d[valid] / b_mag[valid]

        weight_vol = np.where(valid, geom_vol * ne_0, 0.0)
        w_tot_ne = float(np.sum(weight_vol))
        alpha_eff_mean = float(np.sum(weight_vol * alpha_eff_2d) / w_tot_ne) if w_tot_ne > 0.0 else 0.0
        hall_param_eff = (1.0 / alpha_eff_mean) if alpha_eff_mean > 0.0 else float("inf")

        return AzimuthalTransportDiagnostics(
            mode_power_l2=mode_power,
            mode_energies_j=mode_energies,
            dominant_spoke_mode=dom_mode,
            spoke_energy_fraction=spoke_frac,
            spoke_freq_hz=spoke_freq,
            mode_freq_hz=mode_freq,
            e_theta_rms_v_per_m=e_theta_rms,
            e_theta_max_v_per_m=e_theta_max,
            ne_et_corr_2d=ne_et_corr,
            alpha_eff_2d=alpha_eff_2d,
            alpha_eff_mean=alpha_eff_mean,
            mu_perp_eff_2d=mu_perp_eff_2d,
            hall_param_eff=hall_param_eff,
        )

    def get_electron_density_2d(self) -> np.ndarray:
        """Return azimuthally averaged (``m = 0``) electron number density ``n_e(r, z)`` [m^-3]."""

        rec0 = self.rho_e_cos_dev.numpy().reshape(self.modal_shape)[0]
        return np.maximum(-rec0 / ELEMENTARY_CHARGE_C, 0.0).copy()

    def get_ion_density_2d(self) -> np.ndarray:
        """Return azimuthally averaged (``m = 0``) ion number density ``n_i(r, z)`` [m^-3]."""

        rho0 = self.rho_cos_dev.numpy().reshape(self.modal_shape)[0]
        rec0 = self.rho_e_cos_dev.numpy().reshape(self.modal_shape)[0]
        return np.maximum((rho0 - rec0) / ELEMENTARY_CHARGE_C, 0.0).copy()

    def get_e_theta_rms_2d(
        self,
        *,
        e_theta_cos: np.ndarray | None = None,
        e_theta_sin: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return spatially resolved azimuthal RMS electric field ``E_theta_rms(r, z)`` [V/m]."""

        etc = self.e_theta_cos_dev.numpy().reshape(self.modal_shape) if e_theta_cos is None else e_theta_cos
        ets = self.e_theta_sin_dev.numpy().reshape(self.modal_shape) if e_theta_sin is None else e_theta_sin
        et_ms_2d = np.zeros(self.node_shape, dtype=np.float64)
        for m in range(1, self.n_modes):
            et_ms_2d += 0.5 * (etc[m] ** 2 + ets[m] ** 2)
        return np.sqrt(np.maximum(et_ms_2d, 0.0))

    def step(self, *, compute_diagnostics: bool = True) -> WarpAzimuthal3DStepResult:
        """Execute one self-consistent 3D3V spectral-azimuthal PIC cycle."""

        assert wp is not None
        next_step = self.step_count + 1
        push_ions = (next_step % self.config.ion_subcycle) == 0

        if self.config.use_cuda_graph and self.is_cuda:
            if self._step_graph is None:
                self.capture_step_graph()
            wp.capture_launch(self._step_graph)
            self.graph_launch_count += 1
            max_res = self._verify_gpu_pcg_residual() if compute_diagnostics else 0.0
        elif self._step_graph is not None and push_ions:
            wp.capture_launch(self._step_graph)
            self.graph_launch_count += 1
            max_res = self._verify_gpu_pcg_residual() if compute_diagnostics else 0.0
        else:
            self._launch_deposit()
            if self.resolved_poisson_solver == "direct":
                max_res = self._solve_direct_poisson()
            else:
                self._launch_gpu_pcg_poisson()
                max_res = self._verify_gpu_pcg_residual()
                self._launch_compute_efield()
            self._launch_push(push_ions=push_ions)

        self.step_count = next_step
        self.time_s = self.step_count * self.config.dt_s
        self._last_max_res = max_res

        if not compute_diagnostics:
            empty_m = np.zeros((0, 0, 0), dtype=np.float64)
            return WarpAzimuthal3DStepResult(
                step=self.step_count,
                time_s=self.time_s,
                phi_cos=empty_m,
                phi_sin=empty_m,
                e_r_cos=empty_m,
                e_r_sin=empty_m,
                e_theta_cos=empty_m,
                e_theta_sin=empty_m,
                e_z_cos=empty_m,
                e_z_sin=empty_m,
                diagnostics=None,
                electron_count=self._e_buf.count,
                ion_count=self._i_buf.count,
                absorbed_electrons={"anode": 0, "exit": 0, "wall": 0},
                absorbed_ions={"anode": 0, "exit": 0, "wall": 0},
                max_mode_residual_l2=max_res,
            )

        phi_c = self.phi_cos_dev.numpy().reshape(self.modal_shape).copy()
        phi_s = self.phi_sin_dev.numpy().reshape(self.modal_shape).copy()
        er_c = self.e_r_cos_dev.numpy().reshape(self.modal_shape).copy()
        er_s = self.e_r_sin_dev.numpy().reshape(self.modal_shape).copy()
        et_c = self.e_theta_cos_dev.numpy().reshape(self.modal_shape).copy()
        et_s = self.e_theta_sin_dev.numpy().reshape(self.modal_shape).copy()
        ez_c = self.e_z_cos_dev.numpy().reshape(self.modal_shape).copy()
        ez_s = self.e_z_sin_dev.numpy().reshape(self.modal_shape).copy()

        dt_diag = (
            (self.time_s - self._last_diag_time_s)
            if self._last_diag_time_s is not None
            else self.config.dt_s
        )
        self._last_diag_time_s = self.time_s

        diag = self.compute_diagnostics(
            phi_cos=phi_c,
            phi_sin=phi_s,
            e_r_cos=er_c,
            e_theta_cos=et_c,
            e_theta_sin=et_s,
            e_z_cos=ez_c,
            dt_elapsed_s=dt_diag,
        )

        abs_e = self._abs_e_dev.numpy()
        abs_i = self._abs_i_dev.numpy()
        e_alive = int(np.count_nonzero(self._e_buf.alive.numpy()[: self._e_buf.count])) if self._e_buf.count > 0 else 0
        i_alive = int(np.count_nonzero(self._i_buf.alive.numpy()[: self._i_buf.count])) if self._i_buf.count > 0 else 0

        return WarpAzimuthal3DStepResult(
            step=self.step_count,
            time_s=self.time_s,
            phi_cos=phi_c,
            phi_sin=phi_s,
            e_r_cos=er_c,
            e_r_sin=er_s,
            e_theta_cos=et_c,
            e_theta_sin=et_s,
            e_z_cos=ez_c,
            e_z_sin=ez_s,
            diagnostics=diag,
            electron_count=e_alive,
            ion_count=i_alive,
            absorbed_electrons={"anode": int(abs_e[0]), "exit": int(abs_e[1]), "wall": int(abs_e[2])},
            absorbed_ions={"anode": int(abs_i[0]), "exit": int(abs_i[1]), "wall": int(abs_i[2])},
            max_mode_residual_l2=max_res,
        )

    def run(self, steps: int, *, diagnostics_every: int = 1) -> list[WarpAzimuthal3DStepResult]:
        """Advance ``steps`` 3D3V spectral-azimuthal PIC cycles."""

        n_steps = _int_min("steps", steps, 0)
        d_every = _int_min("diagnostics_every", diagnostics_every, 1)
        out: list[WarpAzimuthal3DStepResult] = []
        for s in range(1, n_steps + 1):
            do_diag = (s % d_every == 0) or (s == n_steps)
            out.append(self.step(compute_diagnostics=do_diag))
        return out


__all__ = [
    "AzimuthalTransportDiagnostics",
    "WarpAzimuthal3DConfig",
    "WarpAzimuthal3DEngine",
    "WarpAzimuthal3DStepResult",
    "canonical_angular_momentum",
]
