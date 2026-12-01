"""Self-consistent local ECDI anomalous transport closure (CPU + NVIDIA Warp).

Implements the kinetic Electron Cyclotron Drift Instability (ECDI) saturation
scaling of Lafleur, Baalrud & Chabert (Phys. Plasmas 23, 053503, 2016) modulated
by magnetic-cusp field alignment:

* Cross-field electric field component:
  ``E_perp = |E_r B_z - E_z B_r| / max(|B|, min_b_t)`` (``= |E| sin(theta_EB)``).
* Cusp-mirror alignment suppression:
  ``align_factor = clip(E_perp / max(|E|, 1e-12), 0, 1) ** cusp_mirror_suppression``,
  so parallel-to-``B`` cusp regions (``E || B``) naturally suppress anomalous
  cross-field transport to ``alpha_min``.
* Electron ``E x B`` drift Mach number ``M = v_d / max(c_s, 1.0)`` with
  ``v_d = E_perp / max(|B|, min_b_t)`` and ion acoustic speed
  ``c_s = sqrt(e * max(T_e_ev, 0.5) / m_i)``.
* Saturated ECDI collision frequency:
  ``nu_ecdi = c_ecdi * omega_pi * (M / (1 + mach_saturation * M)) * align_factor``
  where ``omega_pi = sqrt(n_e e^2 / (eps_0 m_i))`` and
  ``omega_ce = e |B| / m_e``.
* Effective local Bohm parameter:
  ``alpha_target = clamp(nu_ecdi / max(omega_ce, 1.0), alpha_min, alpha_max)``
  for nodes with ``n_e >= min_density_per_m3`` and ``|B| >= min_b_t`` (and
  ``alpha_min`` otherwise), smoothed across steps with an exponential moving
  average (EMA).

The Warp implementation packs all scalar parameters into a fixed ``float64``
device array so the kernel launch is CUDA-graph-capturable with zero host
synchronization.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite, sqrt
from numbers import Real
from typing import Any

import numpy as np

from .models import (
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_PER_M,
    EV_J,
    XENON_MASS_KG,
    PIC2DValidationError,
)

try:
    import warp as wp
except (ImportError, RuntimeError):  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]


_MIN_E_MAG_V_PER_M = 1.0e-12
_MIN_TE_EV = 0.5
_MIN_CS_M_PER_S = 1.0
_MIN_OMEGA_CE_RAD_PER_S = 1.0

# Fixed layout of the device-resident float64 parameter vector packed by
# ``ecdi_params_array`` for CUDA-graph-capturable launches.
ECDI_PARAM_C_ECDI = 0
ECDI_PARAM_MACH_SAT = 1
ECDI_PARAM_ALPHA_MIN = 2
ECDI_PARAM_ALPHA_MAX = 3
ECDI_PARAM_MIN_DENSITY = 4
ECDI_PARAM_MIN_B = 5
ECDI_PARAM_CUSP_EXP = 6
ECDI_PARAM_RELAX = 7
ECDI_PARAM_CS_SAFE = 8
ECDI_PARAM_OMEGA_PI_COEFF = 9
ECDI_PARAM_E_OVER_ME = 10
ECDI_PARAM_E_C = 11
ECDI_PARAM_COUNT = 12


def _finite_real(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise PIC2DValidationError(f"{name} must be a real scalar, not {type(value).__name__}")
    converted = float(value)
    if not isfinite(converted):
        raise PIC2DValidationError(f"{name} must be finite")
    return converted


def _positive_real(name: str, value: object) -> float:
    converted = _finite_real(name, value)
    if converted <= 0.0:
        raise PIC2DValidationError(f"{name} must be positive")
    return converted


def _nonnegative_real(name: str, value: object) -> float:
    converted = _finite_real(name, value)
    if converted < 0.0:
        raise PIC2DValidationError(f"{name} must be non-negative")
    return converted


def _int_at_least(name: str, value: object, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise PIC2DValidationError(f"{name} must be an integer")
    converted = int(value)
    if converted < minimum:
        raise PIC2DValidationError(f"{name} must be >= {minimum}")
    return converted


@dataclass(frozen=True, slots=True)
class LocalECDIConfig:
    """Configuration for the self-consistent local ECDI anomalous transport closure."""

    enabled: bool = False
    c_ecdi: float = 0.08
    mach_saturation: float = 0.1
    alpha_min: float = 1.0e-3
    alpha_max: float = 0.50
    min_density_per_m3: float = 1.0e15
    min_b_t: float = 1.0e-3
    cusp_mirror_suppression: float = 1.0
    reference_te_ev: float = 10.0
    relaxation_factor: float = 0.2
    update_interval_steps: int = 10

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, (bool, np.bool_)):
            raise PIC2DValidationError("enabled must be a boolean")
        enabled = bool(self.enabled)
        c_ecdi = _nonnegative_real("c_ecdi", self.c_ecdi)
        mach_sat = _nonnegative_real("mach_saturation", self.mach_saturation)
        alpha_min = _nonnegative_real("alpha_min", self.alpha_min)
        alpha_max = _positive_real("alpha_max", self.alpha_max)
        if alpha_min > alpha_max:
            raise PIC2DValidationError("alpha_min must not exceed alpha_max")
        min_density = _positive_real("min_density_per_m3", self.min_density_per_m3)
        min_b = _positive_real("min_b_t", self.min_b_t)
        cusp_exp = _nonnegative_real("cusp_mirror_suppression", self.cusp_mirror_suppression)
        ref_te = _positive_real("reference_te_ev", self.reference_te_ev)
        relax = _positive_real("relaxation_factor", self.relaxation_factor)
        if relax > 1.0:
            raise PIC2DValidationError("relaxation_factor must lie in (0, 1]")
        interval = _int_at_least("update_interval_steps", self.update_interval_steps, 1)

        object.__setattr__(self, "enabled", enabled)
        object.__setattr__(self, "c_ecdi", c_ecdi)
        object.__setattr__(self, "mach_saturation", mach_sat)
        object.__setattr__(self, "alpha_min", alpha_min)
        object.__setattr__(self, "alpha_max", alpha_max)
        object.__setattr__(self, "min_density_per_m3", min_density)
        object.__setattr__(self, "min_b_t", min_b)
        object.__setattr__(self, "cusp_mirror_suppression", cusp_exp)
        object.__setattr__(self, "reference_te_ev", ref_te)
        object.__setattr__(self, "relaxation_factor", relax)
        object.__setattr__(self, "update_interval_steps", interval)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "c_ecdi": self.c_ecdi,
            "mach_saturation": self.mach_saturation,
            "alpha_min": self.alpha_min,
            "alpha_max": self.alpha_max,
            "min_density_per_m3": self.min_density_per_m3,
            "min_b_t": self.min_b_t,
            "cusp_mirror_suppression": self.cusp_mirror_suppression,
            "reference_te_ev": self.reference_te_ev,
            "relaxation_factor": self.relaxation_factor,
            "update_interval_steps": self.update_interval_steps,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LocalECDIConfig:
        if not isinstance(data, Mapping):
            raise PIC2DValidationError("LocalECDIConfig.from_dict expects a mapping")
        allowed = {
            "enabled",
            "c_ecdi",
            "mach_saturation",
            "alpha_min",
            "alpha_max",
            "min_density_per_m3",
            "min_b_t",
            "cusp_mirror_suppression",
            "reference_te_ev",
            "relaxation_factor",
            "update_interval_steps",
        }
        unknown = sorted(set(data.keys()) - allowed)
        if unknown:
            raise PIC2DValidationError(f"Unknown LocalECDIConfig keys: {unknown}")
        return cls(**{key: data[key] for key in data})


def _ecdi_params_host(config: LocalECDIConfig, ion_mass_kg: float) -> np.ndarray:
    m_i = _positive_real("ion_mass_kg", ion_mass_kg)
    c_s_safe = max(sqrt(EV_J * max(config.reference_te_ev, _MIN_TE_EV) / m_i), _MIN_CS_M_PER_S)
    omega_pi_coeff = (ELEMENTARY_CHARGE_C * ELEMENTARY_CHARGE_C) / (EPSILON_0_F_PER_M * m_i)
    e_over_me = ELEMENTARY_CHARGE_C / ELECTRON_MASS_KG
    params = np.empty(ECDI_PARAM_COUNT, dtype=np.float64)
    params[ECDI_PARAM_C_ECDI] = config.c_ecdi
    params[ECDI_PARAM_MACH_SAT] = config.mach_saturation
    params[ECDI_PARAM_ALPHA_MIN] = config.alpha_min
    params[ECDI_PARAM_ALPHA_MAX] = config.alpha_max
    params[ECDI_PARAM_MIN_DENSITY] = config.min_density_per_m3
    params[ECDI_PARAM_MIN_B] = config.min_b_t
    params[ECDI_PARAM_CUSP_EXP] = config.cusp_mirror_suppression
    params[ECDI_PARAM_RELAX] = config.relaxation_factor
    params[ECDI_PARAM_CS_SAFE] = c_s_safe
    params[ECDI_PARAM_OMEGA_PI_COEFF] = omega_pi_coeff
    params[ECDI_PARAM_E_OVER_ME] = e_over_me
    params[ECDI_PARAM_E_C] = ELEMENTARY_CHARGE_C
    return params


def compute_local_ecdi_alpha_cpu(
    n_e: np.ndarray,
    e_r: np.ndarray,
    e_z: np.ndarray,
    b_r: np.ndarray,
    b_z: np.ndarray,
    *,
    config: LocalECDIConfig,
    ion_mass_kg: float = XENON_MASS_KG,
    t_e_ev: np.ndarray | float | None = None,
    alpha_prev: np.ndarray | None = None,
) -> np.ndarray:
    """Pure NumPy reference computation of the local ECDI Bohm parameter ``alpha``.

    Parameters
    ----------
    n_e, e_r, e_z, b_r, b_z:
        Equal-shape arrays (flat ``(nr+1)*(nz+1)`` or 2-D ``(nr+1, nz+1)``) of
        electron density [m^-3], electric field [V/m], and magnetic field [T].
    config:
        Validated :class:`LocalECDIConfig`.
    ion_mass_kg:
        Ion species mass [kg] (defaults to :data:`XENON_MASS_KG`).
    t_e_ev:
        Optional local electron temperature [eV] as a scalar or array matching
        ``n_e``.  Falls back to ``config.reference_te_ev`` when omitted; values
        below 0.5 eV are floored at 0.5 eV.
    alpha_prev:
        Optional previous ``alpha`` array of the same shape for EMA temporal
        smoothing.  When omitted (or ``config.relaxation_factor >= 1.0``),
        ``alpha_target`` is returned directly.
    """
    m_i = _positive_real("ion_mass_kg", ion_mass_kg)
    n_e_arr = np.asarray(n_e, dtype=np.float64)
    e_r_arr = np.asarray(e_r, dtype=np.float64)
    e_z_arr = np.asarray(e_z, dtype=np.float64)
    b_r_arr = np.asarray(b_r, dtype=np.float64)
    b_z_arr = np.asarray(b_z, dtype=np.float64)

    shape = n_e_arr.shape
    for name, arr in (("e_r", e_r_arr), ("e_z", e_z_arr), ("b_r", b_r_arr), ("b_z", b_z_arr)):
        if arr.shape != shape:
            raise PIC2DValidationError(f"{name} shape {arr.shape} must match n_e shape {shape}")

    if t_e_ev is None:
        te_eff: float | np.ndarray = max(config.reference_te_ev, _MIN_TE_EV)
    elif isinstance(t_e_ev, (bool, np.bool_)):
        raise PIC2DValidationError("t_e_ev must be a real scalar or array, not bool")
    elif isinstance(t_e_ev, Real):
        te_scalar = _finite_real("t_e_ev", t_e_ev)
        te_eff = max(te_scalar, _MIN_TE_EV)
    else:
        te_arr = np.asarray(t_e_ev, dtype=np.float64)
        if te_arr.ndim == 0:
            te_eff = max(_finite_real("t_e_ev", float(te_arr)), _MIN_TE_EV)
        elif te_arr.shape == shape:
            te_eff = np.maximum(te_arr, _MIN_TE_EV)
        else:
            raise PIC2DValidationError(
                f"t_e_ev shape {te_arr.shape} must match n_e shape {shape}"
            )

    c_s_safe = np.maximum(np.sqrt(EV_J * te_eff / m_i), _MIN_CS_M_PER_S)

    b_mag = np.sqrt(b_r_arr * b_r_arr + b_z_arr * b_z_arr)
    e_mag = np.sqrt(e_r_arr * e_r_arr + e_z_arr * e_z_arr)
    b_safe = np.maximum(b_mag, config.min_b_t)
    e_perp = np.abs(e_r_arr * b_z_arr - e_z_arr * b_r_arr) / b_safe
    sin_theta = np.clip(e_perp / np.maximum(e_mag, _MIN_E_MAG_V_PER_M), 0.0, 1.0)

    p_exp = config.cusp_mirror_suppression
    if p_exp == 0.0:
        align_factor = np.ones_like(sin_theta)
    elif p_exp == 1.0:
        align_factor = sin_theta
    else:
        align_factor = np.power(sin_theta, p_exp)

    v_d = e_perp / b_safe
    mach = v_d / c_s_safe

    omega_pi_coeff = (ELEMENTARY_CHARGE_C * ELEMENTARY_CHARGE_C) / (EPSILON_0_F_PER_M * m_i)
    omega_pi = np.sqrt(np.maximum(n_e_arr, 0.0) * omega_pi_coeff)
    omega_ce = b_mag * (ELEMENTARY_CHARGE_C / ELECTRON_MASS_KG)

    nu_ecdi = (
        config.c_ecdi
        * omega_pi
        * (mach / (1.0 + config.mach_saturation * mach))
        * align_factor
    )
    alpha_clamped = np.clip(
        nu_ecdi / np.maximum(omega_ce, _MIN_OMEGA_CE_RAD_PER_S),
        config.alpha_min,
        config.alpha_max,
    )
    active = (n_e_arr >= config.min_density_per_m3) & (b_mag >= config.min_b_t)
    alpha_target = np.where(active, alpha_clamped, config.alpha_min)

    if alpha_prev is not None:
        prev_arr = np.asarray(alpha_prev, dtype=np.float64)
        if prev_arr.shape != shape:
            raise PIC2DValidationError(
                f"alpha_prev shape {prev_arr.shape} must match n_e shape {shape}"
            )
        if config.relaxation_factor < 1.0:
            alpha_out = (
                (1.0 - config.relaxation_factor) * prev_arr
                + config.relaxation_factor * alpha_target
            )
        else:
            alpha_out = alpha_target
    else:
        alpha_out = alpha_target

    return np.ascontiguousarray(alpha_out, dtype=np.float64)


def compute_local_ecdi_alpha_from_charge_cpu(
    q_e: np.ndarray,
    inv_node_vol: np.ndarray,
    e_r: np.ndarray,
    e_z: np.ndarray,
    b_r: np.ndarray,
    b_z: np.ndarray,
    *,
    config: LocalECDIConfig,
    ion_mass_kg: float = XENON_MASS_KG,
    t_e_ev: np.ndarray | float | None = None,
    alpha_prev: np.ndarray | None = None,
) -> np.ndarray:
    """Compute local ECDI ``alpha`` from deposited electron charge and ``1 / V_node``."""
    q_e_arr = np.asarray(q_e, dtype=np.float64)
    inv_vol_arr = np.asarray(inv_node_vol, dtype=np.float64)
    if q_e_arr.shape != inv_vol_arr.shape:
        raise PIC2DValidationError(
            f"q_e shape {q_e_arr.shape} must match inv_node_vol shape {inv_vol_arr.shape}"
        )
    n_e = np.abs(q_e_arr) * inv_vol_arr / ELEMENTARY_CHARGE_C
    return compute_local_ecdi_alpha_cpu(
        n_e,
        e_r,
        e_z,
        b_r,
        b_z,
        config=config,
        ion_mass_kg=ion_mass_kg,
        t_e_ev=t_e_ev,
        alpha_prev=alpha_prev,
    )


def sample_local_alpha_bilinear_cpu(
    alpha_node: np.ndarray,
    nr: int,
    nz: int,
    dr: float,
    dz: float,
    z_min: float,
    rp: np.ndarray | float,
    zp: np.ndarray | float,
) -> np.ndarray:
    """Clamped bilinear interpolation of ``alpha(r, z)`` matching Warp's sampler."""
    alpha_flat = np.asarray(alpha_node, dtype=np.float64).ravel()
    expected = (nr + 1) * (nz + 1)
    if alpha_flat.size != expected:
        raise PIC2DValidationError(
            f"alpha_node has {alpha_flat.size} entries, expected (nr+1)*(nz+1) = {expected}"
        )
    rp_arr = np.asarray(rp, dtype=np.float64)
    zp_arr = np.asarray(zp, dtype=np.float64)
    fr = np.clip(rp_arr / dr, 0.0, float(nr))
    fz = np.clip((zp_arr - z_min) / dz, 0.0, float(nz))
    i = np.clip(np.floor(fr).astype(np.int64), 0, nr - 1)
    j = np.clip(np.floor(fz).astype(np.int64), 0, nz - 1)
    s = fr - i
    t = fz - j
    w00 = (1.0 - s) * (1.0 - t)
    w10 = s * (1.0 - t)
    w01 = (1.0 - s) * t
    w11 = s * t
    stride = nz + 1
    n00 = i * stride + j
    n10 = n00 + stride
    n01 = n00 + 1
    n11 = n10 + 1
    return (
        w00 * alpha_flat[n00]
        + w10 * alpha_flat[n10]
        + w01 * alpha_flat[n01]
        + w11 * alpha_flat[n11]
    )


def sample_local_alpha_bilinear_stretched_cpu(
    alpha_node: np.ndarray,
    grid_or_masks: Any,
    rp: np.ndarray | float,
    zp: np.ndarray | float,
) -> np.ndarray:
    """Clamped bilinear interpolation of ``alpha(r, z)`` on a stretched mesh."""
    from .stretched_mesh import stretched_cell_index

    sgrid = getattr(grid_or_masks, "stretched_grid", grid_or_masks)
    nr, nz = sgrid.cell_shape
    alpha_flat = np.asarray(alpha_node, dtype=np.float64).ravel()
    expected = (nr + 1) * (nz + 1)
    if alpha_flat.size != expected:
        raise PIC2DValidationError(
            f"alpha_node has {alpha_flat.size} entries, expected (nr+1)*(nz+1) = {expected}"
        )
    rp_arr = np.clip(np.asarray(rp, dtype=np.float64), 0.0, float(sgrid.geometry.max_radius_m))
    zp_arr = np.clip(
        np.asarray(zp, dtype=np.float64),
        float(sgrid.geometry.z_min_m),
        float(sgrid.geometry.domain_z_max_m),
    )
    i, j, s, t = stretched_cell_index(sgrid, rp_arr, zp_arr)
    w00 = (1.0 - s) * (1.0 - t)
    w10 = s * (1.0 - t)
    w01 = (1.0 - s) * t
    w11 = s * t
    stride = nz + 1
    n00 = i * stride + j
    n10 = n00 + stride
    n01 = n00 + 1
    n11 = n10 + 1
    return (
        w00 * alpha_flat[n00]
        + w10 * alpha_flat[n10]
        + w01 * alpha_flat[n01]
        + w11 * alpha_flat[n11]
    )


if wp is not None:
    F64 = wp.float64

    def ecdi_params_array(
        config: LocalECDIConfig,
        ion_mass_kg: float = XENON_MASS_KG,
        device: Any = "cpu",
    ) -> Any:
        """Pack scalar ECDI closure constants into a fixed ``wp.float64`` device array."""
        wp.init()
        dev = wp.get_device(device) if isinstance(device, str) else device
        host = _ecdi_params_host(config, ion_mass_kg)
        return wp.array(host, dtype=wp.float64, device=dev)

    @wp.kernel
    def ecdi_local_alpha_kernel(
        q_e: wp.array(dtype=F64),
        inv_vol: wp.array(dtype=F64),
        e_r: wp.array(dtype=F64),
        e_z: wp.array(dtype=F64),
        b_r: wp.array(dtype=F64),
        b_z: wp.array(dtype=F64),
        plasma_node: wp.array(dtype=wp.int32),
        params: wp.array(dtype=F64),
        do_relax: int,
        alpha_out: wp.array(dtype=F64),
    ):
        """Update nodal local Bohm parameter ``alpha_out[n]`` from local fields and ``q_e``."""
        n = wp.tid()
        c_ecdi = params[ECDI_PARAM_C_ECDI]
        mach_sat = params[ECDI_PARAM_MACH_SAT]
        alpha_min = params[ECDI_PARAM_ALPHA_MIN]
        alpha_max = params[ECDI_PARAM_ALPHA_MAX]
        min_density = params[ECDI_PARAM_MIN_DENSITY]
        min_b = params[ECDI_PARAM_MIN_B]
        cusp_exp = params[ECDI_PARAM_CUSP_EXP]
        relax = params[ECDI_PARAM_RELAX]
        c_s_safe = params[ECDI_PARAM_CS_SAFE]
        omega_pi_coeff = params[ECDI_PARAM_OMEGA_PI_COEFF]
        e_over_me = params[ECDI_PARAM_E_OVER_ME]
        e_c = params[ECDI_PARAM_E_C]

        alpha_target = alpha_min
        if plasma_node[n] != 0:
            n_e = wp.abs(q_e[n]) * inv_vol[n] / e_c
            br = b_r[n]
            bz = b_z[n]
            b_mag = wp.sqrt(br * br + bz * bz)
            if n_e >= min_density and b_mag >= min_b:
                er = e_r[n]
                ez = e_z[n]
                e_mag = wp.sqrt(er * er + ez * ez)
                b_safe = wp.max(b_mag, min_b)
                e_perp = wp.abs(er * bz - ez * br) / b_safe
                sin_theta = wp.clamp(
                    e_perp / wp.max(e_mag, F64(1.0e-12)),
                    F64(0.0),
                    F64(1.0),
                )
                align_factor = F64(1.0)
                if cusp_exp == F64(0.0):
                    align_factor = F64(1.0)
                elif cusp_exp == F64(1.0):
                    align_factor = sin_theta
                else:
                    align_factor = wp.pow(sin_theta, cusp_exp)
                v_d = e_perp / b_safe
                mach = v_d / c_s_safe
                omega_pi = wp.sqrt(n_e * omega_pi_coeff)
                omega_ce = b_mag * e_over_me
                nu_ecdi = (
                    c_ecdi
                    * omega_pi
                    * (mach / (F64(1.0) + mach_sat * mach))
                    * align_factor
                )
                alpha_target = wp.clamp(
                    nu_ecdi / wp.max(omega_ce, F64(1.0)),
                    alpha_min,
                    alpha_max,
                )

        if do_relax != 0 and relax < F64(1.0):
            alpha_out[n] = (F64(1.0) - relax) * alpha_out[n] + relax * alpha_target
        else:
            alpha_out[n] = alpha_target

    @wp.func
    def sample_local_alpha_bilinear(
        alpha_node: wp.array(dtype=F64),
        nr: int,
        nz: int,
        dr: F64,
        dz: F64,
        z_min: F64,
        rp: F64,
        zp: F64,
    ) -> F64:
        """Clamped bilinear interpolation of ``alpha(r, z)`` on a flat ``(nr+1, nz+1)`` mesh."""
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
        return (
            w00 * alpha_node[n00]
            + w10 * alpha_node[n10]
            + w01 * alpha_node[n01]
            + w11 * alpha_node[n11]
        )

    from .stretched_mesh import wp_stretched_cell_index_1d

    @wp.func
    def sample_local_alpha_bilinear_stretched(
        alpha_node: wp.array(dtype=F64),
        nr: int,
        nz: int,
        r_nodes: wp.array(dtype=F64),
        z_nodes: wp.array(dtype=F64),
        dr_cells: wp.array(dtype=F64),
        dz_cells: wp.array(dtype=F64),
        r_max: F64,
        z_min: F64,
        z_max: F64,
        r_kind: int,
        r_strength: F64,
        r_anchor: F64,
        z_kind: int,
        z_strength: F64,
        z_anchor: F64,
        rp: F64,
        zp: F64,
    ) -> F64:
        """Clamped bilinear interpolation of ``alpha(r, z)`` on a stretched ``(nr+1, nz+1)`` mesh."""
        rc = wp.clamp(rp, F64(0.0), r_max)
        zc = wp.clamp(zp, z_min, z_max)
        i = wp_stretched_cell_index_1d(rc, F64(0.0), r_max, nr, r_kind, r_strength, r_anchor, r_nodes)
        j = wp_stretched_cell_index_1d(zc, z_min, z_max, nz, z_kind, z_strength, z_anchor, z_nodes)
        s = wp.clamp((rc - r_nodes[i]) / dr_cells[i], F64(0.0), F64(1.0))
        t = wp.clamp((zc - z_nodes[j]) / dz_cells[j], F64(0.0), F64(1.0))
        w00 = (F64(1.0) - s) * (F64(1.0) - t)
        w10 = s * (F64(1.0) - t)
        w01 = (F64(1.0) - s) * t
        w11 = s * t
        stride = nz + 1
        n00 = i * stride + j
        n10 = n00 + stride
        n01 = n00 + 1
        n11 = n10 + 1
        return (
            w00 * alpha_node[n00]
            + w10 * alpha_node[n10]
            + w01 * alpha_node[n01]
            + w11 * alpha_node[n11]
        )

    class WarpLocalECDIStage:
        """Lightweight device-resident stage holding ECDI parameters and nodal ``alpha``."""

        def __init__(
            self,
            config: LocalECDIConfig,
            node_count: int,
            device: Any = "cpu",
            *,
            ion_mass_kg: float = XENON_MASS_KG,
            plasma_node_mask: np.ndarray | None = None,
        ) -> None:
            wp.init()
            self.config = config
            self.node_count = _int_at_least("node_count", node_count, 1)
            self.ion_mass_kg = _positive_real("ion_mass_kg", ion_mass_kg)
            self.device = wp.get_device(device) if isinstance(device, str) else device
            self.d_params = ecdi_params_array(config, self.ion_mass_kg, self.device)
            init_alpha = np.full(self.node_count, config.alpha_min, dtype=np.float64)
            self.d_alpha_node = wp.array(init_alpha, dtype=wp.float64, device=self.device)
            if plasma_node_mask is not None:
                mask_flat = np.asarray(plasma_node_mask).ravel() != 0
                if mask_flat.size != self.node_count:
                    raise PIC2DValidationError(
                        f"plasma_node_mask size {mask_flat.size} != node_count {self.node_count}"
                    )
                self._plasma_node_mask: np.ndarray | None = mask_flat
            else:
                self._plasma_node_mask = None
            self._last_plasma_node_dev: Any = None

        def reset(self) -> None:
            """Reset ``d_alpha_node`` back to ``config.alpha_min``."""
            self.d_alpha_node.fill_(self.config.alpha_min)

        def launch(
            self,
            q_e: Any,
            inv_vol: Any,
            e_r: Any,
            e_z: Any,
            b_r: Any,
            b_z: Any,
            plasma_node: Any,
            *,
            do_relax: bool = True,
        ) -> None:
            """Launch ``ecdi_local_alpha_kernel`` in-place (zero host synchronization)."""
            self._last_plasma_node_dev = plasma_node
            wp.launch(
                ecdi_local_alpha_kernel,
                dim=self.node_count,
                inputs=[
                    q_e,
                    inv_vol,
                    e_r,
                    e_z,
                    b_r,
                    b_z,
                    plasma_node,
                    self.d_params,
                    1 if do_relax else 0,
                    self.d_alpha_node,
                ],
                device=self.device,
            )

        def summary_cpu(
            self,
            plasma_node_mask: np.ndarray | None = None,
        ) -> dict[str, float]:
            """Read back ``d_alpha_node`` and return summary stats over plasma nodes."""
            alpha_host = np.asarray(self.d_alpha_node.numpy(), dtype=np.float64).ravel()
            if plasma_node_mask is not None:
                mask = np.asarray(plasma_node_mask).ravel() != 0
                if mask.size != self.node_count:
                    raise PIC2DValidationError(
                        f"plasma_node_mask size {mask.size} != node_count {self.node_count}"
                    )
            elif self._plasma_node_mask is not None:
                mask = self._plasma_node_mask
            elif self._last_plasma_node_dev is not None:
                mask = np.asarray(self._last_plasma_node_dev.numpy()).ravel() != 0
            else:
                mask = np.ones(self.node_count, dtype=bool)

            vals = alpha_host[mask]
            if vals.size == 0:
                floor = float(self.config.alpha_min)
                return {
                    "alpha_min": floor,
                    "alpha_mean": floor,
                    "alpha_max": floor,
                    "alpha_p95": floor,
                }
            return {
                "alpha_min": float(np.min(vals)),
                "alpha_mean": float(np.mean(vals)),
                "alpha_max": float(np.max(vals)),
                "alpha_p95": float(np.percentile(vals, 95.0)),
            }
