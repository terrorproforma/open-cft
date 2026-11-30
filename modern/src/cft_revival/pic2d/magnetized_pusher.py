"""High-accuracy exact-angle and adaptive sub-cycled magnetized orbit pushers (CPU + Warp).

Lifts the standard Boris cyclotron-resolution ceiling (``omega_ce * dt <= 0.2``) in
strong magnetic cusps and mirrors by providing two complementary methods that share
identical float64 arithmetic on CPU (NumPy) and NVIDIA Warp (CPU / CUDA):

* **Method A — Exact-Angle Relativistic Boris** (:func:`exact_angle_boris_push` /
  :func:`exact_angle_boris_wp`): replaces the Pade tangent rotation
  ``t = q B dt / (2 m gamma)`` (whose discrete frequency compresses as
  ``2 arctan(omega_c dt / 2) / dt``) with the exact Rodrigues rotation by
  ``theta = q |B| dt / (m gamma)`` about ``b_hat = B / |B|``, paired with the
  singularity-free exact perpendicular electric-field integral
  ``f1(theta) = sin(theta) / theta`` and ``f2(theta) = 2 sin^2(theta / 2) / theta``.
  This eliminates the ``theta = pi`` tangent pole, recovers the exact relativistic
  cyclotron phase and ``|v|^2`` invariance for all ``omega_c * dt``, and preserves
  the exact ``E x B / B^2`` drift velocity even at ``omega_c * dt >= 2.0``.
* **Method B — Adaptive Sub-Cycled Curved-B Pusher** (:func:`subcycled_curved_b_push` /
  :func:`subcycled_push_kernel`): chooses a per-particle substep count
  ``n_sub = clamp(ceil(omega_c * |dt| / max_sub_omega_ce_dt), 1, max_substeps)``
  from local ``|B(r, z)|`` and executes ``n_sub`` Strang-split (Drift-Kick-Drift)
  exact-angle Rodrigues + meridional position substeps, re-sampling ``B(r, z)`` at
  every substep midpoint while keeping ``E`` frozen across the outer step.  The
  time-symmetric DKD splitting remains second-order accurate even as ``n_sub`` varies
  spatially across steep magnetic cusps and mirrors, conserving magnetic moment
  ``mu = p_perp^2 / (2 m B)`` and mirror reflection points at ``omega_ce * dt = 2..4``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Any, Literal, NamedTuple

import numpy as np

from .kernels import boris_push
from .models import LIGHT_SPEED_M_PER_S, Grid2D, PIC2DDeviceError, PIC2DValidationError

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

PusherMode = Literal["boris", "exact_angle", "subcycled"]
VALID_PUSHER_MODES: tuple[PusherMode, ...] = ("boris", "exact_angle", "subcycled")
_SMALL_ANGLE_RAD = 1.0e-4


@dataclass(frozen=True, slots=True)
class MagnetizedPusherConfig:
    """Configuration for the magnetized orbit pusher."""

    mode: PusherMode = "exact_angle"
    max_sub_omega_ce_dt: float = 0.2
    max_substeps: int = 16

    def __post_init__(self) -> None:
        if self.mode not in VALID_PUSHER_MODES:
            raise PIC2DValidationError(
                f"mode must be one of {VALID_PUSHER_MODES}, got {self.mode!r}"
            )
        if isinstance(self.max_sub_omega_ce_dt, (bool, np.bool_)) or not isinstance(
            self.max_sub_omega_ce_dt, Real
        ):
            raise PIC2DValidationError("max_sub_omega_ce_dt must be a real scalar")
        max_omega = float(self.max_sub_omega_ce_dt)
        if not isfinite(max_omega) or max_omega <= 0.0:
            raise PIC2DValidationError("max_sub_omega_ce_dt must be finite and positive")
        object.__setattr__(self, "max_sub_omega_ce_dt", max_omega)

        if isinstance(self.max_substeps, (bool, np.bool_)) or not isinstance(
            self.max_substeps, (int, np.integer)
        ):
            raise PIC2DValidationError("max_substeps must be an integer")
        n_max = int(self.max_substeps)
        if n_max < 1:
            raise PIC2DValidationError("max_substeps must be >= 1")
        object.__setattr__(self, "max_substeps", n_max)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "max_sub_omega_ce_dt": self.max_sub_omega_ce_dt,
            "max_substeps": self.max_substeps,
        }


class SubcycledPushResult(NamedTuple):
    """Output of :func:`subcycled_curved_b_push` and :func:`push_magnetized`."""

    r_m: np.ndarray
    z_m: np.ndarray
    vr_m_per_s: np.ndarray
    vt_m_per_s: np.ndarray
    vz_m_per_s: np.ndarray
    n_sub: np.ndarray


def _sinc_and_cosc(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(sin(theta)/theta, (1 - cos(theta))/theta)`` without cancellation or poles."""

    abs_t = np.abs(theta)
    small = abs_t < _SMALL_ANGLE_RAD
    t_safe = np.where(small, 1.0, theta)
    t2 = theta * theta
    f1_small = 1.0 - t2 * (1.0 / 6.0 - t2 / 120.0)
    f2_small = theta * (0.5 - t2 * (1.0 / 24.0 - t2 / 720.0))
    sin_half = np.sin(0.5 * t_safe)
    f1_large = np.sin(t_safe) / t_safe
    f2_large = (2.0 * sin_half * sin_half) / t_safe
    return np.where(small, f1_small, f1_large), np.where(small, f2_small, f2_large)


def _meridional_drift(
    r_m: np.ndarray,
    z_m: np.ndarray,
    vr: np.ndarray,
    vt: np.ndarray,
    vz: np.ndarray,
    dt_s: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Advance ``(r, z)`` in the meridional Cartesian plane and rotate ``(vr, vt)`` back."""

    x = r_m + vr * dt_s
    y = vt * dt_s
    r_new = np.sqrt(x * x + y * y)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos_a = np.where(r_new > 0.0, x / r_new, 1.0)
        sin_a = np.where(r_new > 0.0, y / r_new, 0.0)
    vr_new = vr * cos_a + vt * sin_a
    vt_new = -vr * sin_a + vt * cos_a
    z_new = z_m + vz * dt_s
    return r_new, z_new, vr_new, vt_new


def gather_b_clamped(
    grid: Grid2D,
    b_r_t: np.ndarray,
    b_z_t: np.ndarray,
    r_m: np.ndarray,
    z_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Bilinearly gather ``(B_r, B_z)`` with domain clamping (matches Warp ``gather_b_bilinear_wp``)."""

    nr = grid.radial_cells
    nz = grid.axial_cells
    fr = np.clip(r_m / grid.dr_m, 0.0, float(nr))
    fz = np.clip((z_m - grid.geometry.z_min_m) / grid.dz_m, 0.0, float(nz))
    i = np.clip(np.floor(fr).astype(np.int64), 0, nr - 1)
    j = np.clip(np.floor(fz).astype(np.int64), 0, nz - 1)
    s = fr - i
    t = fz - j
    w00 = (1.0 - s) * (1.0 - t)
    w10 = s * (1.0 - t)
    w01 = (1.0 - s) * t
    w11 = s * t
    br = (
        w00 * b_r_t[i, j]
        + w10 * b_r_t[i + 1, j]
        + w01 * b_r_t[i, j + 1]
        + w11 * b_r_t[i + 1, j + 1]
    )
    bz = (
        w00 * b_z_t[i, j]
        + w10 * b_z_t[i + 1, j]
        + w01 * b_z_t[i, j + 1]
        + w11 * b_z_t[i + 1, j + 1]
    )
    return br, bz


def exact_angle_boris_push(
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    ex: np.ndarray,
    ez: np.ndarray,
    bx: np.ndarray,
    bz: np.ndarray,
    charge_c: float,
    mass_kg: float,
    dt_s: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact-angle relativistic Boris push with ``E = (ex, 0, ez)``, ``B = (bx, 0, bz)``.

    Replaces the standard Boris Pade tangent rotation with an exact Rodrigues
    rotation by ``theta = q |B| dt / (m gamma_m)`` about ``b_hat = B / |B|`` and
    evaluates the perpendicular electric impulse via the singularity-free exact
    integrals ``sin(theta)/theta`` and ``(1 - cos(theta))/theta``.

    Properties:
    * Zero singularity at ``theta = pi`` (and all odd multiples of ``pi``) and
      smooth reduction to pure electric acceleration at ``|B| = 0``.
    * Exact cyclotron frequency and exact ``|v|^2`` conservation for all
      ``omega_c * dt`` when ``E = 0``.
    * Exact ``v_E = E x B / B^2`` drift velocity for all ``omega_c * dt`` in
      uniform crossed ``E, B`` fields.
    """

    vx = np.asarray(vx, dtype=np.float64)
    vy = np.asarray(vy, dtype=np.float64)
    vz = np.asarray(vz, dtype=np.float64)
    ex = np.asarray(ex, dtype=np.float64)
    ez = np.asarray(ez, dtype=np.float64)
    bx = np.asarray(bx, dtype=np.float64)
    bz = np.asarray(bz, dtype=np.float64)
    dt = np.asarray(dt_s, dtype=np.float64)

    if vx.size == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy()

    c2 = LIGHT_SPEED_M_PER_S**2
    inv_c2 = 1.0 / c2
    speed2 = vx * vx + vy * vy + vz * vz
    if np.any(speed2 >= c2):
        raise PIC2DValidationError("Exact-angle Boris input velocity is superluminal")

    gamma = 1.0 / np.sqrt(1.0 - speed2 * inv_c2)
    ux = gamma * vx
    uy = gamma * vy
    uz = gamma * vz

    b_mag = np.sqrt(bx * bx + bz * bz)
    with np.errstate(invalid="ignore", divide="ignore"):
        bhx = np.where(b_mag > 0.0, bx / b_mag, 0.0)
        bhz = np.where(b_mag > 0.0, bz / b_mag, 0.0)

    # Decompose u and E into components parallel and perpendicular to b_hat = (bhx, 0, bhz).
    u_par = ux * bhx + uz * bhz
    u_par_x = u_par * bhx
    u_par_z = u_par * bhz
    u_perp_x = ux - u_par_x
    u_perp_y = uy
    u_perp_z = uz - u_par_z

    # u_perp x b_hat
    uxb_x = u_perp_y * bhz
    uxb_y = u_perp_z * bhx - u_perp_x * bhz
    uxb_z = -u_perp_y * bhx

    e_par = ex * bhx + ez * bhz
    e_par_x = e_par * bhx
    e_par_z = e_par * bhz
    e_perp_x = ex - e_par_x
    e_perp_z = ez - e_par_z
    # (E_perp x b_hat)_y = E_z b_hat_x - E_x b_hat_z  (x and z components vanish)
    exb_y = ez * bhx - ex * bhz

    qm_dt = (charge_c / mass_kg) * dt
    half_qm_dt = 0.5 * qm_dt

    # Time-centered midpoint Lorentz factor gamma_m at t + dt/2.
    # For E = 0 this reduces identically to gamma; for pure E x B drift v = v_E
    # it equals gamma_E exactly (even relativistically).
    u_mid_par_x = u_par_x + half_qm_dt * e_par_x
    u_mid_par_z = u_par_z + half_qm_dt * e_par_z
    u0_sq = (
        u_mid_par_x * u_mid_par_x
        + u_mid_par_z * u_mid_par_z
        + u_perp_x * u_perp_x
        + u_perp_y * u_perp_y
        + u_perp_z * u_perp_z
    )
    gamma_0 = np.sqrt(1.0 + u0_sq * inv_c2)
    half_theta_0 = (half_qm_dt * b_mag) / gamma_0
    f1_h, f2_h = _sinc_and_cosc(half_theta_0)
    cos_h = np.cos(half_theta_0)
    sin_h = np.sin(half_theta_0)

    u_mid_x = u_mid_par_x + cos_h * u_perp_x + sin_h * uxb_x + half_qm_dt * f1_h * e_perp_x
    u_mid_y = cos_h * u_perp_y + sin_h * uxb_y + half_qm_dt * f2_h * exb_y
    u_mid_z = u_mid_par_z + cos_h * u_perp_z + sin_h * uxb_z + half_qm_dt * f1_h * e_perp_z
    gamma_m = np.sqrt(1.0 + (u_mid_x * u_mid_x + u_mid_y * u_mid_y + u_mid_z * u_mid_z) * inv_c2)

    # Full-step exact Rodrigues rotation + exact perpendicular E integral.
    theta = (qm_dt * b_mag) / gamma_m
    f1, f2 = _sinc_and_cosc(theta)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    ux_n = u_par_x + qm_dt * e_par_x + cos_t * u_perp_x + sin_t * uxb_x + qm_dt * f1 * e_perp_x
    uy_n = cos_t * u_perp_y + sin_t * uxb_y + qm_dt * f2 * exb_y
    uz_n = u_par_z + qm_dt * e_par_z + cos_t * u_perp_z + sin_t * uxb_z + qm_dt * f1 * e_perp_z

    gamma_n = np.sqrt(1.0 + (ux_n * ux_n + uy_n * uy_n + uz_n * uz_n) * inv_c2)
    inv_gamma_n = 1.0 / gamma_n
    return ux_n * inv_gamma_n, uy_n * inv_gamma_n, uz_n * inv_gamma_n


def compute_substep_counts(
    bx: np.ndarray,
    bz: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    charge_c: float,
    mass_kg: float,
    dt_s: float,
    config: MagnetizedPusherConfig,
) -> np.ndarray:
    """Return per-particle adaptive substep count ``clamp(ceil(omega_c |dt| / max_sub), 1, max_substeps)``."""

    bx = np.asarray(bx, dtype=np.float64)
    bz = np.asarray(bz, dtype=np.float64)
    vx = np.asarray(vx, dtype=np.float64)
    vy = np.asarray(vy, dtype=np.float64)
    vz = np.asarray(vz, dtype=np.float64)
    if vx.size == 0:
        return np.empty(0, dtype=np.int32)

    c2 = LIGHT_SPEED_M_PER_S**2
    speed2 = vx * vx + vy * vy + vz * vz
    if np.any(speed2 >= c2):
        raise PIC2DValidationError("Input velocity is superluminal")
    gamma = 1.0 / np.sqrt(1.0 - speed2 / c2)
    b_mag = np.sqrt(bx * bx + bz * bz)
    omega_dt = abs(charge_c) * b_mag * abs(dt_s) / (mass_kg * gamma)
    raw = np.ceil(omega_dt / config.max_sub_omega_ce_dt).astype(np.int64)
    return np.clip(raw, 1, config.max_substeps).astype(np.int32)


def _resolve_b_sampler(
    *,
    grid: Grid2D | None,
    b_r_t: np.ndarray | None,
    b_z_t: np.ndarray | None,
    b_field_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None,
) -> Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    has_grid = grid is not None or b_r_t is not None or b_z_t is not None
    if b_field_fn is not None and has_grid:
        raise PIC2DValidationError(
            "Provide either (grid, b_r_t, b_z_t) or b_field_fn, not both"
        )
    if b_field_fn is not None:
        return b_field_fn
    if grid is None or b_r_t is None or b_z_t is None:
        raise PIC2DValidationError(
            "Must provide either (grid, b_r_t, b_z_t) or b_field_fn"
        )
    b_r_arr = np.asarray(b_r_t, dtype=np.float64)
    b_z_arr = np.asarray(b_z_t, dtype=np.float64)
    if b_r_arr.shape != grid.node_shape or b_z_arr.shape != grid.node_shape:
        raise PIC2DValidationError("b_r_t and b_z_t must match grid.node_shape")

    def _sample(r_pos: np.ndarray, z_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return gather_b_clamped(grid, b_r_arr, b_z_arr, r_pos, z_pos)

    return _sample


def subcycled_curved_b_push(
    r_m: np.ndarray,
    z_m: np.ndarray,
    vr: np.ndarray,
    vt: np.ndarray,
    vz: np.ndarray,
    er: np.ndarray,
    ez: np.ndarray,
    charge_c: float,
    mass_kg: float,
    dt_s: float,
    *,
    grid: Grid2D | None = None,
    b_r_t: np.ndarray | None = None,
    b_z_t: np.ndarray | None = None,
    b_field_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    e_field_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    inside_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    config: MagnetizedPusherConfig | None = None,
) -> SubcycledPushResult:
    """Adaptive sub-cycled curved-B push (Strang-split DKD with exact-angle Rodrigues).

    For each particle, determines
    ``n_sub = clamp(ceil(omega_c(r, z) * |dt| / max_sub_omega_ce_dt), 1, max_substeps)``
    and executes ``n_sub`` leapfrog substeps of size ``dt_sub = dt_s / n_sub``:

    1. Initial meridional half-drift by ``dt_sub / 2``.
    2. For each substep ``k = 0 .. n_sub - 1``:
       - Re-sample ``(B_r, B_z)`` at the substep midpoint ``(r, z)``.
       - Exact-angle relativistic Boris velocity push by ``dt_sub`` with frozen ``(E_r, E_z)``.
       - Meridional drift by ``dt_sub`` (or ``dt_sub / 2`` on the final substep).

    Operation order matches :func:`subcycled_push_kernel` (Warp CPU / CUDA) to float64 roundoff.
    """

    cfg = config if config is not None else MagnetizedPusherConfig(mode="subcycled")
    sample_b = _resolve_b_sampler(grid=grid, b_r_t=b_r_t, b_z_t=b_z_t, b_field_fn=b_field_fn)

    r = np.array(r_m, dtype=np.float64, copy=True)
    z = np.array(z_m, dtype=np.float64, copy=True)
    vr_arr = np.array(vr, dtype=np.float64, copy=True)
    vt_arr = np.array(vt, dtype=np.float64, copy=True)
    vz_arr = np.array(vz, dtype=np.float64, copy=True)
    er_arr = np.asarray(er, dtype=np.float64)
    ez_arr = np.asarray(ez, dtype=np.float64)

    if r.size == 0:
        empty = np.empty(0, dtype=np.float64)
        return SubcycledPushResult(
            empty, empty.copy(), empty.copy(), empty.copy(), empty.copy(), np.empty(0, dtype=np.int32)
        )

    bx0, bz0 = sample_b(r, z)
    n_sub = compute_substep_counts(bx0, bz0, vr_arr, vt_arr, vz_arr, charge_c, mass_kg, dt_s, cfg)
    dt_sub = dt_s / n_sub.astype(np.float64)
    half_dt_sub = 0.5 * dt_sub

    # Initial meridional half-drift for all particles.
    r, z, vr_arr, vt_arr = _meridional_drift(r, z, vr_arr, vt_arr, vz_arr, half_dt_sub)
    alive_mask = np.ones(r.size, dtype=bool)
    if inside_fn is not None:
        alive_mask &= inside_fn(r, z)

    max_n = int(n_sub.max())
    for k in range(max_n):
        active = (k < n_sub) & alive_mask
        if not np.any(active):
            break
        if bool(np.all(active)):
            bx_k, bz_k = sample_b(r, z)
            ex_k, ez_k = (er_arr, ez_arr) if e_field_fn is None else e_field_fn(r, z)
            vr_arr, vt_arr, vz_arr = exact_angle_boris_push(
                vr_arr, vt_arr, vz_arr, ex_k, ez_k, bx_k, bz_k, charge_c, mass_kg, dt_sub
            )
            drift_dt = np.where(k == n_sub - 1, half_dt_sub, dt_sub)
            r, z, vr_arr, vt_arr = _meridional_drift(r, z, vr_arr, vt_arr, vz_arr, drift_dt)
            if inside_fn is not None:
                alive_mask &= inside_fn(r, z)
        else:
            idx = np.flatnonzero(active)
            bx_k, bz_k = sample_b(r[idx], z[idx])
            ex_k, ez_k = (er_arr[idx], ez_arr[idx]) if e_field_fn is None else e_field_fn(r[idx], z[idx])
            vr_k, vt_k, vz_k = exact_angle_boris_push(
                vr_arr[idx],
                vt_arr[idx],
                vz_arr[idx],
                ex_k,
                ez_k,
                bx_k,
                bz_k,
                charge_c,
                mass_kg,
                dt_sub[idx],
            )
            drift_dt = np.where(k == n_sub[idx] - 1, half_dt_sub[idx], dt_sub[idx])
            r_k, z_k, vr_k, vt_k = _meridional_drift(
                r[idx], z[idx], vr_k, vt_k, vz_k, drift_dt
            )
            r[idx] = r_k
            z[idx] = z_k
            vr_arr[idx] = vr_k
            vt_arr[idx] = vt_k
            vz_arr[idx] = vz_k
            if inside_fn is not None:
                alive_mask[idx] &= inside_fn(r_k, z_k)

    return SubcycledPushResult(r, z, vr_arr, vt_arr, vz_arr, n_sub)


def push_magnetized(
    r_m: np.ndarray,
    z_m: np.ndarray,
    vr: np.ndarray,
    vt: np.ndarray,
    vz: np.ndarray,
    er: np.ndarray,
    ez: np.ndarray,
    charge_c: float,
    mass_kg: float,
    dt_s: float,
    *,
    grid: Grid2D | None = None,
    b_r_t: np.ndarray | None = None,
    b_z_t: np.ndarray | None = None,
    b_field_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    e_field_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    inside_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    config: MagnetizedPusherConfig | None = None,
) -> SubcycledPushResult:
    """Dispatch a full synchronous DKD step according to ``config.mode``."""

    cfg = config if config is not None else MagnetizedPusherConfig()
    if cfg.mode == "subcycled":
        return subcycled_curved_b_push(
            r_m,
            z_m,
            vr,
            vt,
            vz,
            er,
            ez,
            charge_c,
            mass_kg,
            dt_s,
            grid=grid,
            b_r_t=b_r_t,
            b_z_t=b_z_t,
            b_field_fn=b_field_fn,
            config=cfg,
        )

    sample_b = _resolve_b_sampler(grid=grid, b_r_t=b_r_t, b_z_t=b_z_t, b_field_fn=b_field_fn)
    r = np.array(r_m, dtype=np.float64, copy=True)
    z = np.array(z_m, dtype=np.float64, copy=True)
    vr_arr = np.array(vr, dtype=np.float64, copy=True)
    vt_arr = np.array(vt, dtype=np.float64, copy=True)
    vz_arr = np.array(vz, dtype=np.float64, copy=True)
    er_arr = np.asarray(er, dtype=np.float64)
    ez_arr = np.asarray(ez, dtype=np.float64)

    if r.size == 0:
        empty = np.empty(0, dtype=np.float64)
        return SubcycledPushResult(
            empty, empty.copy(), empty.copy(), empty.copy(), empty.copy(), np.empty(0, dtype=np.int32)
        )

    half_dt = 0.5 * dt_s
    r, z, vr_arr, vt_arr = _meridional_drift(r, z, vr_arr, vt_arr, vz_arr, half_dt)
    bx, bz = sample_b(r, z)
    if cfg.mode == "boris":
        vr_arr, vt_arr, vz_arr = boris_push(
            vr_arr, vt_arr, vz_arr, er_arr, ez_arr, bx, bz, charge_c, mass_kg, dt_s
        )
    else:
        vr_arr, vt_arr, vz_arr = exact_angle_boris_push(
            vr_arr, vt_arr, vz_arr, er_arr, ez_arr, bx, bz, charge_c, mass_kg, dt_s
        )
    r, z, vr_arr, vt_arr = _meridional_drift(r, z, vr_arr, vt_arr, vz_arr, half_dt)
    n_sub = np.ones(r.shape, dtype=np.int32)
    return SubcycledPushResult(r, z, vr_arr, vt_arr, vz_arr, n_sub)


def magnetic_moment_j_per_t(
    vr: np.ndarray,
    vt: np.ndarray,
    vz: np.ndarray,
    br: np.ndarray,
    bz: np.ndarray,
    mass_kg: float,
    *,
    relativistic: bool = True,
) -> np.ndarray:
    """Compute per-particle magnetic moment ``mu = p_perp^2 / (2 m |B|)`` (or ``m v_perp^2 / (2 |B|)``)."""

    vr = np.asarray(vr, dtype=np.float64)
    vt = np.asarray(vt, dtype=np.float64)
    vz = np.asarray(vz, dtype=np.float64)
    br = np.asarray(br, dtype=np.float64)
    bz = np.asarray(bz, dtype=np.float64)
    b_mag = np.sqrt(br * br + bz * bz)
    if np.any(b_mag <= 0.0):
        raise PIC2DValidationError("Magnetic moment requires |B| > 0")
    bhx = br / b_mag
    bhz = bz / b_mag
    v_par = vr * bhx + vz * bhz
    v_perp_x = vr - v_par * bhx
    v_perp_z = vz - v_par * bhz
    v_perp2 = v_perp_x * v_perp_x + vt * vt + v_perp_z * v_perp_z
    if relativistic:
        c2 = LIGHT_SPEED_M_PER_S**2
        v2 = vr * vr + vt * vt + vz * vz
        gamma2 = 1.0 / (1.0 - v2 / c2)
        return 0.5 * mass_kg * gamma2 * v_perp2 / b_mag
    return 0.5 * mass_kg * v_perp2 / b_mag


# ==============================================================================
# NVIDIA Warp device functions & kernels (CPU / CUDA)
# ==============================================================================

if wp is not None:
    F64 = wp.float64

    @wp.func
    def _sinc_wp(theta: F64) -> F64:
        if wp.abs(theta) < F64(1.0e-4):
            t2 = theta * theta
            return F64(1.0) - t2 * (F64(1.0) / F64(6.0) - t2 / F64(120.0))
        return wp.sin(theta) / theta

    @wp.func
    def _cosc_wp(theta: F64) -> F64:
        if wp.abs(theta) < F64(1.0e-4):
            t2 = theta * theta
            return theta * (F64(0.5) - t2 * (F64(1.0) / F64(24.0) - t2 / F64(720.0)))
        sin_half = wp.sin(F64(0.5) * theta)
        return (F64(2.0) * sin_half * sin_half) / theta

    @wp.func
    def exact_angle_boris_wp(
        vx: F64,
        vy: F64,
        vz: F64,
        ex: F64,
        ez: F64,
        bx: F64,
        bz: F64,
        charge: F64,
        mass: F64,
        dt: F64,
    ) -> wp.vec3d:
        """Exact-angle relativistic Boris push (Warp device function matching CPU to roundoff)."""

        c = F64(299792458.0)
        inv_c2 = F64(1.0) / (c * c)
        speed2 = vx * vx + vy * vy + vz * vz
        gamma = F64(1.0) / wp.sqrt(F64(1.0) - speed2 * inv_c2)
        ux = gamma * vx
        uy = gamma * vy
        uz = gamma * vz

        b_mag = wp.sqrt(bx * bx + bz * bz)
        bhx = F64(0.0)
        bhz = F64(0.0)
        if b_mag > F64(0.0):
            bhx = bx / b_mag
            bhz = bz / b_mag

        u_par = ux * bhx + uz * bhz
        u_par_x = u_par * bhx
        u_par_z = u_par * bhz
        u_perp_x = ux - u_par_x
        u_perp_y = uy
        u_perp_z = uz - u_par_z

        uxb_x = u_perp_y * bhz
        uxb_y = u_perp_z * bhx - u_perp_x * bhz
        uxb_z = -u_perp_y * bhx

        e_par = ex * bhx + ez * bhz
        e_par_x = e_par * bhx
        e_par_z = e_par * bhz
        e_perp_x = ex - e_par_x
        e_perp_z = ez - e_par_z
        exb_y = ez * bhx - ex * bhz

        qm_dt = (charge / mass) * dt
        half_qm_dt = F64(0.5) * qm_dt

        u_mid_par_x = u_par_x + half_qm_dt * e_par_x
        u_mid_par_z = u_par_z + half_qm_dt * e_par_z
        u0_sq = (
            u_mid_par_x * u_mid_par_x
            + u_mid_par_z * u_mid_par_z
            + u_perp_x * u_perp_x
            + u_perp_y * u_perp_y
            + u_perp_z * u_perp_z
        )
        gamma_0 = wp.sqrt(F64(1.0) + u0_sq * inv_c2)
        half_theta_0 = (half_qm_dt * b_mag) / gamma_0
        f1_h = _sinc_wp(half_theta_0)
        f2_h = _cosc_wp(half_theta_0)
        cos_h = wp.cos(half_theta_0)
        sin_h = wp.sin(half_theta_0)

        u_mid_x = u_mid_par_x + cos_h * u_perp_x + sin_h * uxb_x + half_qm_dt * f1_h * e_perp_x
        u_mid_y = cos_h * u_perp_y + sin_h * uxb_y + half_qm_dt * f2_h * exb_y
        u_mid_z = u_mid_par_z + cos_h * u_perp_z + sin_h * uxb_z + half_qm_dt * f1_h * e_perp_z
        gamma_m = wp.sqrt(
            F64(1.0) + (u_mid_x * u_mid_x + u_mid_y * u_mid_y + u_mid_z * u_mid_z) * inv_c2
        )

        theta = (qm_dt * b_mag) / gamma_m
        f1 = _sinc_wp(theta)
        f2 = _cosc_wp(theta)
        cos_t = wp.cos(theta)
        sin_t = wp.sin(theta)

        ux_n = u_par_x + qm_dt * e_par_x + cos_t * u_perp_x + sin_t * uxb_x + qm_dt * f1 * e_perp_x
        uy_n = cos_t * u_perp_y + sin_t * uxb_y + qm_dt * f2 * exb_y
        uz_n = u_par_z + qm_dt * e_par_z + cos_t * u_perp_z + sin_t * uxb_z + qm_dt * f1 * e_perp_z

        gamma_n = wp.sqrt(F64(1.0) + (ux_n * ux_n + uy_n * uy_n + uz_n * uz_n) * inv_c2)
        inv_gamma_n = F64(1.0) / gamma_n
        return wp.vec3d(ux_n * inv_gamma_n, uy_n * inv_gamma_n, uz_n * inv_gamma_n)

    @wp.func
    def gather_b_bilinear_wp(
        b_r: wp.array(dtype=F64),
        b_z: wp.array(dtype=F64),
        rp: F64,
        zp: F64,
        dr: F64,
        dz: F64,
        z_min: F64,
        nr: int,
        nz: int,
    ) -> wp.vec2d:
        """Clamped bilinear gather of ``(B_r, B_z)`` from flattened ``(nr+1, nz+1)`` node arrays."""

        fr = wp.clamp(rp / dr, F64(0.0), F64(nr))
        fz = wp.clamp((zp - z_min) / dz, F64(0.0), F64(nz))
        i = wp.clamp(int(wp.floor(fr)), 0, nr - 1)
        j = wp.clamp(int(wp.floor(fz)), 0, nz - 1)
        s = fr - F64(i)
        t = fz - F64(j)
        w00 = (F64(1.0) - s) * (F64(1.0) - t)
        w10 = s * (F64(1.0) - t)
        w01 = (F64(1.0) - s) * t
        w11 = s * t
        stride = nz + 1
        n00 = i * stride + j
        n10 = n00 + stride
        n01 = n00 + 1
        n11 = n10 + 1
        br = w00 * b_r[n00] + w10 * b_r[n10] + w01 * b_r[n01] + w11 * b_r[n11]
        bz = w00 * b_z[n00] + w10 * b_z[n10] + w01 * b_z[n01] + w11 * b_z[n11]
        return wp.vec2d(br, bz)

    @wp.kernel
    def exact_angle_boris_kernel(
        vr: wp.array(dtype=F64),
        vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64),
        er: wp.array(dtype=F64),
        ez: wp.array(dtype=F64),
        br: wp.array(dtype=F64),
        bz: wp.array(dtype=F64),
        charge: F64,
        mass: F64,
        dt: F64,
        vr_out: wp.array(dtype=F64),
        vt_out: wp.array(dtype=F64),
        vz_out: wp.array(dtype=F64),
    ):
        p = wp.tid()
        v = exact_angle_boris_wp(
            vr[p], vt[p], vz[p], er[p], ez[p], br[p], bz[p], charge, mass, dt
        )
        vr_out[p] = v[0]
        vt_out[p] = v[1]
        vz_out[p] = v[2]

    @wp.kernel
    def subcycled_push_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64),
        vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64),
        alive: wp.array(dtype=wp.int32),
        er: wp.array(dtype=F64),
        ez: wp.array(dtype=F64),
        b_r: wp.array(dtype=F64),
        b_z: wp.array(dtype=F64),
        dr: F64,
        dz: F64,
        z_min: F64,
        nr: int,
        nz: int,
        charge: F64,
        mass: F64,
        dt: F64,
        max_sub_omega_ce_dt: F64,
        max_substeps: int,
        n_sub_out: wp.array(dtype=wp.int32),
    ):
        """Adaptive sub-cycled curved-B pusher kernel matching :func:`subcycled_curved_b_push`."""

        p = wp.tid()
        if alive[p] == 0:
            n_sub_out[p] = 0
            return

        rp = r[p]
        zp = z[p]
        vrp = vr[p]
        vtp = vt[p]
        vzp = vz[p]
        erp = er[p]
        ezp = ez[p]

        c = F64(299792458.0)
        inv_c2 = F64(1.0) / (c * c)
        speed2 = vrp * vrp + vtp * vtp + vzp * vzp
        gamma0 = F64(1.0) / wp.sqrt(F64(1.0) - speed2 * inv_c2)
        b0 = gather_b_bilinear_wp(b_r, b_z, rp, zp, dr, dz, z_min, nr, nz)
        b_mag0 = wp.sqrt(b0[0] * b0[0] + b0[1] * b0[1])
        omega_dt = wp.abs(charge) * b_mag0 * wp.abs(dt) / (mass * gamma0)
        n_sub = wp.clamp(int(wp.ceil(omega_dt / max_sub_omega_ce_dt)), 1, max_substeps)
        n_sub_out[p] = n_sub

        dt_sub = dt / F64(n_sub)
        half_dt_sub = F64(0.5) * dt_sub

        # Initial meridional half-drift
        x = rp + vrp * half_dt_sub
        y = vtp * half_dt_sub
        r_new = wp.sqrt(x * x + y * y)
        cos_a = F64(1.0)
        sin_a = F64(0.0)
        if r_new > F64(0.0):
            cos_a = x / r_new
            sin_a = y / r_new
        vr_next = vrp * cos_a + vtp * sin_a
        vt_next = -vrp * sin_a + vtp * cos_a
        rp = r_new
        zp = zp + vzp * half_dt_sub
        vrp = vr_next
        vtp = vt_next

        # Sub-cycled midpoint B-resample + exact-angle velocity push + meridional drift
        for k in range(n_sub):
            b_k = gather_b_bilinear_wp(b_r, b_z, rp, zp, dr, dz, z_min, nr, nz)
            v_new = exact_angle_boris_wp(
                vrp, vtp, vzp, erp, ezp, b_k[0], b_k[1], charge, mass, dt_sub
            )
            vrp = v_new[0]
            vtp = v_new[1]
            vzp = v_new[2]

            drift_dt = dt_sub
            if k == n_sub - 1:
                drift_dt = half_dt_sub
            x = rp + vrp * drift_dt
            y = vtp * drift_dt
            r_new = wp.sqrt(x * x + y * y)
            cos_a = F64(1.0)
            sin_a = F64(0.0)
            if r_new > F64(0.0):
                cos_a = x / r_new
                sin_a = y / r_new
            vr_next = vrp * cos_a + vtp * sin_a
            vt_next = -vrp * sin_a + vtp * cos_a
            rp = r_new
            zp = zp + vzp * drift_dt
            vrp = vr_next
            vtp = vt_next

        r[p] = rp
        z[p] = zp
        vr[p] = vrp
        vt[p] = vtp
        vz[p] = vzp


def _resolve_warp_device(device: str) -> Any:
    if wp is None:
        raise PIC2DDeviceError("NVIDIA Warp is unavailable")
    wp.init()
    requested = device.strip().lower()
    if requested == "cuda":
        requested = "cuda:0"
    if requested != "cpu" and not requested.startswith("cuda:"):
        raise PIC2DDeviceError("device must be 'cpu', 'cuda', or 'cuda:N'")
    try:
        return wp.get_device(requested)
    except (RuntimeError, ValueError) as error:
        raise PIC2DDeviceError(f"Warp device {requested!r} is unavailable") from error


def run_exact_angle_boris_warp(
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    ex: np.ndarray,
    ez: np.ndarray,
    bx: np.ndarray,
    bz: np.ndarray,
    charge_c: float,
    mass_kg: float,
    dt_s: float,
    *,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run :func:`exact_angle_boris_kernel` on a Warp device (``'cpu'`` or ``'cuda:0'``)."""

    vx_a = np.ascontiguousarray(vx, dtype=np.float64)
    vy_a = np.ascontiguousarray(vy, dtype=np.float64)
    vz_a = np.ascontiguousarray(vz, dtype=np.float64)
    ex_a = np.ascontiguousarray(ex, dtype=np.float64)
    ez_a = np.ascontiguousarray(ez, dtype=np.float64)
    bx_a = np.ascontiguousarray(bx, dtype=np.float64)
    bz_a = np.ascontiguousarray(bz, dtype=np.float64)
    count = int(vx_a.size)
    if count == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy()

    dev = _resolve_warp_device(device)
    vr_d = wp.array(vx_a, dtype=wp.float64, device=dev)
    vt_d = wp.array(vy_a, dtype=wp.float64, device=dev)
    vz_d = wp.array(vz_a, dtype=wp.float64, device=dev)
    er_d = wp.array(ex_a, dtype=wp.float64, device=dev)
    ez_d = wp.array(ez_a, dtype=wp.float64, device=dev)
    br_d = wp.array(bx_a, dtype=wp.float64, device=dev)
    bz_d = wp.array(bz_a, dtype=wp.float64, device=dev)
    vr_out = wp.empty(count, dtype=wp.float64, device=dev)
    vt_out = wp.empty(count, dtype=wp.float64, device=dev)
    vz_out = wp.empty(count, dtype=wp.float64, device=dev)

    wp.launch(
        exact_angle_boris_kernel,
        dim=count,
        inputs=[
            vr_d,
            vt_d,
            vz_d,
            er_d,
            ez_d,
            br_d,
            bz_d,
            float(charge_c),
            float(mass_kg),
            float(dt_s),
            vr_out,
            vt_out,
            vz_out,
        ],
        device=dev,
    )
    wp.synchronize_device(dev)
    return vr_out.numpy(), vt_out.numpy(), vz_out.numpy()


def run_subcycled_push_warp(
    r_m: np.ndarray,
    z_m: np.ndarray,
    vr: np.ndarray,
    vt: np.ndarray,
    vz: np.ndarray,
    er: np.ndarray,
    ez: np.ndarray,
    grid: Grid2D,
    b_r_t: np.ndarray,
    b_z_t: np.ndarray,
    charge_c: float,
    mass_kg: float,
    dt_s: float,
    *,
    config: MagnetizedPusherConfig | None = None,
    alive: np.ndarray | None = None,
    device: str = "cpu",
) -> SubcycledPushResult:
    """Run :func:`subcycled_push_kernel` on a Warp device (``'cpu'`` or ``'cuda:0'``)."""

    cfg = config if config is not None else MagnetizedPusherConfig(mode="subcycled")
    r_a = np.ascontiguousarray(r_m, dtype=np.float64)
    z_a = np.ascontiguousarray(z_m, dtype=np.float64)
    vr_a = np.ascontiguousarray(vr, dtype=np.float64)
    vt_a = np.ascontiguousarray(vt, dtype=np.float64)
    vz_a = np.ascontiguousarray(vz, dtype=np.float64)
    er_a = np.ascontiguousarray(er, dtype=np.float64)
    ez_a = np.ascontiguousarray(ez, dtype=np.float64)
    count = int(r_a.size)
    if count == 0:
        empty = np.empty(0, dtype=np.float64)
        return SubcycledPushResult(
            empty, empty.copy(), empty.copy(), empty.copy(), empty.copy(), np.empty(0, dtype=np.int32)
        )

    b_r_arr = np.ascontiguousarray(b_r_t, dtype=np.float64)
    b_z_arr = np.ascontiguousarray(b_z_t, dtype=np.float64)
    if b_r_arr.shape != grid.node_shape or b_z_arr.shape != grid.node_shape:
        raise PIC2DValidationError("b_r_t and b_z_t must match grid.node_shape")

    alive_a = (
        np.ones(count, dtype=np.int32)
        if alive is None
        else np.ascontiguousarray(alive, dtype=np.int32)
    )

    dev = _resolve_warp_device(device)
    r_d = wp.array(r_a, dtype=wp.float64, device=dev)
    z_d = wp.array(z_a, dtype=wp.float64, device=dev)
    vr_d = wp.array(vr_a, dtype=wp.float64, device=dev)
    vt_d = wp.array(vt_a, dtype=wp.float64, device=dev)
    vz_d = wp.array(vz_a, dtype=wp.float64, device=dev)
    alive_d = wp.array(alive_a, dtype=wp.int32, device=dev)
    er_d = wp.array(er_a, dtype=wp.float64, device=dev)
    ez_d = wp.array(ez_a, dtype=wp.float64, device=dev)
    br_d = wp.array(b_r_arr.ravel(), dtype=wp.float64, device=dev)
    bz_d = wp.array(b_z_arr.ravel(), dtype=wp.float64, device=dev)
    n_sub_d = wp.zeros(count, dtype=wp.int32, device=dev)

    wp.launch(
        subcycled_push_kernel,
        dim=count,
        inputs=[
            r_d,
            z_d,
            vr_d,
            vt_d,
            vz_d,
            alive_d,
            er_d,
            ez_d,
            br_d,
            bz_d,
            float(grid.dr_m),
            float(grid.dz_m),
            float(grid.geometry.z_min_m),
            int(grid.radial_cells),
            int(grid.axial_cells),
            float(charge_c),
            float(mass_kg),
            float(dt_s),
            float(cfg.max_sub_omega_ce_dt),
            int(cfg.max_substeps),
            n_sub_d,
        ],
        device=dev,
    )
    wp.synchronize_device(dev)
    return SubcycledPushResult(
        r_d.numpy(),
        z_d.numpy(),
        vr_d.numpy(),
        vt_d.numpy(),
        vz_d.numpy(),
        n_sub_d.numpy(),
    )


__all__ = [
    "VALID_PUSHER_MODES",
    "MagnetizedPusherConfig",
    "PusherMode",
    "SubcycledPushResult",
    "compute_substep_counts",
    "exact_angle_boris_push",
    "gather_b_clamped",
    "magnetic_moment_j_per_t",
    "push_magnetized",
    "run_exact_angle_boris_warp",
    "run_subcycled_push_warp",
    "subcycled_curved_b_push",
]
if wp is not None:
    __all__.extend(
        [
            "exact_angle_boris_kernel",
            "exact_angle_boris_wp",
            "gather_b_bilinear_wp",
            "subcycled_push_kernel",
        ]
    )
