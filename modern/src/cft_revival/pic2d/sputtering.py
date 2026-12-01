# ruff: noqa: SIM102
"""Section B2: Ceramic channel sputtering erosion and wall breakthrough lifetime model.

Physics
-------
Calibrated xenon-ion (``Xe+ / Xe2+ / Xe3+``) physical sputtering of dielectric
Hall/HEMPT/CFT channel ceramics (Boron Nitride ``BN`` and Alumina ``Al2O3``),
following the Bohdansky-Yamamura / Eckstein-Preuss / Yim-Keidar-Boyd parametric
form (Yamamura & Tawara 1996; Eckstein & Preuss 2003; Yim, Keidar & Boyd 2006;
Garnier et al. 1999; Brandt 2016):

Normal-incidence volumetric sputter yield ``Y_0(E_i)`` in ``m^3 / ion`` (where
``E_i`` is the impact kinetic energy in eV from the particle velocity, already
incorporating ``Z * e * Delta_phi`` sheath acceleration for charge state ``Z``):

* ``Y_0(E_i) = 0`` for ``E_i <= E_th``.
* For ``E_i > E_th``::

      u = E_th / E_i
      Y_0(E_i) = A_vol * (1 - u^(2/3)) * (1 - u)^2
                 * (E_i / E_ref)^p_e / (1 + (E_i / E_peak)^q_e)

Yamamura angular dependence ``F(theta)`` for impact angle ``theta`` from the
local wall surface normal (``cos(theta) = |v . n| / |v|``, ``theta = 0`` is
normal incidence, ``theta = pi / 2`` is grazing)::

      F(theta) = cos(theta)^(-f_angle) * exp(-sigma_angle * (1 / cos(theta) - 1))

with ``F(0) == 1`` and ``F(theta) == 0`` for grazing incidence ``theta >= 89.5 deg``
(``cos(theta) <= cos(89.5 deg)``), where the exponential factor is already
``< 1e-40``, guaranteeing continuity without overflow or NaN.

Total sputtered ceramic volume per real ion impact is::

      V_sput_m3 = yield_multiplier * Y_0(E_i) * F(theta)

and a macro-particle of weight ``W * weight_mult[p]`` deposits
``W * weight_mult[p] * V_sput_m3`` into axial wall column ``j``.

Warp integration
----------------
``sputter_wall_impacts_kernel`` reuses ``see_impact_state_ex`` and
``see_wall_crossing`` from ``.warp_see`` on ion slots flagged with
``wall_hit[p] != 0``.  An explicit ``clear_flag`` argument controls whether
``wall_hit[p]`` is cleared:

* ``clear_flag = 0`` when running BEFORE ``launch_see_stage`` (SEE consumes and
  clears ``wall_hit``);
* ``clear_flag = 1`` when SEE is disabled so ``wall_hit`` is reset each step.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, isfinite, pi, radians
from numbers import Real
from typing import Any

import numpy as np

from .models import (
    ELEMENTARY_CHARGE_C,
    EV_J,
    LIGHT_SPEED_M_PER_S,
    XENON_MASS_KG,
    PIC2DDeviceError,
    PIC2DValidationError,
)
from .see import NORMAL_MINUS_R, NORMAL_MINUS_Z, NORMAL_PLUS_R, NORMAL_PLUS_Z

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

# 1 mm^3 / C = 1e-9 m^3 / (1 C / e) = 1e-9 * e m^3 / ion (~1.602176634e-28 m^3 / ion)
MM3_PER_C_TO_M3_PER_ION: float = 1.0e-9 * ELEMENTARY_CHARGE_C

# Grazing incidence cutoff: F(theta) == 0 for theta >= 89.5 deg (cos(89.5 deg) ~ 8.7265e-3).
GRAZING_CUTOFF_DEG: float = 89.5
COS_THETA_MIN: float = cos(radians(GRAZING_CUTOFF_DEG))

# Exact 2/3 constant shared by CPU and Warp evaluation.
_TWO_THIRDS: float = 2.0 / 3.0

# Seconds per hour and per kilohour (1000 hours) for erosion rate and lifetime conversion.
SECONDS_PER_HOUR: float = 3600.0
SECONDS_PER_KHOUR: float = 3.6e6
MM_PER_M: float = 1.0e3
NM_PER_M: float = 1.0e9

# Warp sputter_params float64 device array layout (CUDA-graph capturable).
SP_THRESHOLD_EV = 0
SP_YIELD_SCALE = 1
SP_E_REF_EV = 2
SP_P_E = 3
SP_E_PEAK_EV = 4
SP_Q_E = 5
SP_F_ANGLE = 6
SP_SIGMA_ANGLE = 7
SP_YIELD_MULTIPLIER = 8
SP_INCLUDE_FRONT_FACE = 9
SP_SIZE = 10


def _validate_finite_positive(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise PIC2DValidationError(f"{name} must be a real scalar")
    out = float(value)
    if not isfinite(out) or out <= 0.0:
        raise PIC2DValidationError(f"{name} must be finite and positive")
    return out


def _validate_finite_nonnegative(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise PIC2DValidationError(f"{name} must be a real scalar")
    out = float(value)
    if not isfinite(out) or out < 0.0:
        raise PIC2DValidationError(f"{name} must be finite and non-negative")
    return out


@dataclass(frozen=True, slots=True)
class SputterMaterial:
    """Calibrated ceramic sputtering constants for Xe-ion bombardment."""

    name: str
    density_kg_m3: float
    threshold_ev: float
    yield_scale_m3_per_ion: float
    e_ref_ev: float
    p_e: float
    e_peak_ev: float
    q_e: float
    f_angle: float
    sigma_angle: float
    source: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise PIC2DValidationError("sputter material name must be a non-empty string")
        for attr in ("density_kg_m3", "threshold_ev", "e_ref_ev", "e_peak_ev"):
            _validate_finite_positive(f"sputter material {self.name}.{attr}", getattr(self, attr))
        for attr in ("yield_scale_m3_per_ion", "p_e", "q_e", "f_angle", "sigma_angle"):
            _validate_finite_nonnegative(
                f"sputter material {self.name}.{attr}", getattr(self, attr)
            )
        if self.f_angle > 0.0 and self.sigma_angle <= 0.0:
            raise PIC2DValidationError(
                f"sputter material {self.name}: sigma_angle must be positive when f_angle > 0"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "density_kg_m3": self.density_kg_m3,
            "threshold_ev": self.threshold_ev,
            "yield_scale_m3_per_ion": self.yield_scale_m3_per_ion,
            "e_ref_ev": self.e_ref_ev,
            "p_e": self.p_e,
            "e_peak_ev": self.e_peak_ev,
            "q_e": self.q_e,
            "f_angle": self.f_angle,
            "sigma_angle": self.sigma_angle,
            "source": self.source,
        }


SPUTTER_MATERIALS: dict[str, SputterMaterial] = {
    "BN": SputterMaterial(
        name="BN",
        density_kg_m3=2100.0,
        threshold_ev=35.0,
        # Calibrated to Y_vol(300 eV, 0 deg) = 0.045 mm^3/C (~7.21e-30 m^3/ion)
        # and Y_vol(500 eV, 0 deg) = 0.094 mm^3/C; angular peak ~2.38x at 67.7 deg.
        yield_scale_m3_per_ion=1.2755429699962952e-29,
        e_ref_ev=300.0,
        p_e=1.15,
        e_peak_ev=4000.0,
        q_e=1.15,
        f_angle=2.5,
        sigma_angle=0.95,
        source=(
            "Boron Nitride (HBC/HP grade) under Xe+ impact calibrated to Garnier et al. 1999 "
            "and Yim-Keidar-Boyd 2006: E_th = 35 eV, Y_vol(300 eV, 0 deg) = 0.045 mm^3/C, "
            "Y_vol(500 eV, 0 deg) = 0.094 mm^3/C, Yamamura peak 2.38x at 67.7 deg"
        ),
    ),
    "Al2O3": SputterMaterial(
        name="Al2O3",
        density_kg_m3=3950.0,
        threshold_ev=45.0,
        # Calibrated to Y_vol(300 eV, 0 deg) = 0.020 mm^3/C (~3.20e-30 m^3/ion)
        # and Y_vol(500 eV, 0 deg) = 0.047 mm^3/C; angular peak ~2.07x at 66.4 deg.
        yield_scale_m3_per_ion=6.389021810615578e-30,
        e_ref_ev=300.0,
        p_e=1.25,
        e_peak_ev=4500.0,
        q_e=1.25,
        f_angle=2.3,
        sigma_angle=0.92,
        source=(
            "Alumina (Brandt 2016 CFT ceramic) under Xe+ impact calibrated to Eckstein-Preuss "
            "2003 / Yamamura-Tawara 1996: E_th = 45 eV, Y_vol(300 eV, 0 deg) = 0.020 mm^3/C, "
            "Y_vol(500 eV, 0 deg) = 0.047 mm^3/C, Yamamura peak 2.07x at 66.4 deg"
        ),
    ),
}

_MATERIAL_LOOKUP: dict[str, SputterMaterial] = {
    key.lower(): mat for key, mat in SPUTTER_MATERIALS.items()
}


def resolve_sputter_material(name: str | SputterMaterial) -> SputterMaterial:
    """Case-insensitive lookup of a built-in ``SputterMaterial`` (or pass-through)."""

    if isinstance(name, SputterMaterial):
        return name
    if not isinstance(name, str):
        raise PIC2DValidationError(
            f"sputter material must be a string or SputterMaterial, not {type(name).__name__}"
        )
    key = name.strip().lower()
    if key not in _MATERIAL_LOOKUP:
        raise PIC2DValidationError(
            f"unknown sputter material {name!r}; expected one of {sorted(SPUTTER_MATERIALS)}"
        )
    return _MATERIAL_LOOKUP[key]


@dataclass(frozen=True, slots=True)
class SputterConfig:
    """Configuration for ceramic channel sputtering erosion and lifetime tracking."""

    enabled: bool = False
    material: str = "Al2O3"
    wall_thickness_m: float = 1.0e-3
    yield_multiplier: float = 1.0
    include_front_face: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise PIC2DValidationError("sputtering.enabled must be a bool")
        if not isinstance(self.include_front_face, bool):
            raise PIC2DValidationError("sputtering.include_front_face must be a bool")
        resolve_sputter_material(self.material)
        _validate_finite_positive("sputtering.wall_thickness_m", self.wall_thickness_m)
        _validate_finite_nonnegative("sputtering.yield_multiplier", self.yield_multiplier)

    def resolved_material(self) -> SputterMaterial:
        return resolve_sputter_material(self.material)

    def to_dict(self) -> dict[str, Any]:
        mat = self.resolved_material()
        return {
            "enabled": self.enabled,
            "material": mat.name,
            "wall_thickness_m": float(self.wall_thickness_m),
            "yield_multiplier": float(self.yield_multiplier),
            "include_front_face": self.include_front_face,
            "constants": mat.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SputterConfig:
        if not isinstance(data, dict):
            raise PIC2DValidationError("SputterConfig.from_dict expects a dict")
        return cls(
            enabled=data.get("enabled", False),
            material=data.get("material", "Al2O3"),
            wall_thickness_m=data.get("wall_thickness_m", 1.0e-3),
            yield_multiplier=data.get("yield_multiplier", 1.0),
            include_front_face=data.get("include_front_face", False),
        )


def yamamura_angular_factor(
    cos_theta: np.ndarray | float,
    material: str | SputterMaterial,
) -> np.ndarray | float:
    """Yamamura angular sputtering enhancement ``F(theta)`` from ``cos(theta)``."""

    mat = resolve_sputter_material(material)
    is_scalar = not isinstance(cos_theta, np.ndarray) and np.ndim(cos_theta) == 0
    c_raw = np.asarray(cos_theta, dtype=np.float64)
    c = np.minimum(c_raw, 1.0)
    valid = c > COS_THETA_MIN
    safe_c = np.where(valid, c, 1.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        f_ang = np.power(safe_c, -mat.f_angle) * np.exp(
            -mat.sigma_angle * (1.0 / safe_c - 1.0)
        )
    out = np.where(valid, f_ang, 0.0)
    if is_scalar:
        return float(out)
    return out


def sputter_yield_m3_per_ion(
    energy_ev: np.ndarray | float,
    cos_theta: np.ndarray | float,
    material: str | SputterMaterial,
    yield_multiplier: float = 1.0,
) -> np.ndarray | float:
    """Volumetric sputter yield ``V_sput`` in ``m^3 / ion`` at ``(energy_ev, cos_theta)``."""

    mat = resolve_sputter_material(material)
    mult = _validate_finite_nonnegative("yield_multiplier", yield_multiplier)
    is_scalar = (
        not isinstance(energy_ev, np.ndarray)
        and not isinstance(cos_theta, np.ndarray)
        and np.ndim(energy_ev) == 0
        and np.ndim(cos_theta) == 0
    )
    e_arr, c_raw = np.broadcast_arrays(
        np.asarray(energy_ev, dtype=np.float64),
        np.asarray(cos_theta, dtype=np.float64),
    )
    if mult <= 0.0:
        if is_scalar:
            return 0.0
        return np.zeros(e_arr.shape, dtype=np.float64)

    c = np.minimum(c_raw, 1.0)
    valid = (e_arr > mat.threshold_ev) & (c > COS_THETA_MIN)
    safe_e = np.where(valid, e_arr, mat.threshold_ev + 1.0)
    safe_c = np.where(valid, c, 1.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        u = mat.threshold_ev / safe_e
        one_minus_u = 1.0 - u
        y0 = (
            mat.yield_scale_m3_per_ion
            * (1.0 - np.power(u, _TWO_THIRDS))
            * one_minus_u
            * one_minus_u
            * np.power(safe_e / mat.e_ref_ev, mat.p_e)
            / (1.0 + np.power(safe_e / mat.e_peak_ev, mat.q_e))
        )
        f_ang = np.power(safe_c, -mat.f_angle) * np.exp(
            -mat.sigma_angle * (1.0 / safe_c - 1.0)
        )
        vol = mult * y0 * f_ang
    out = np.where(valid, vol, 0.0)
    if is_scalar:
        return float(out)
    return out


def sputter_yield_mm3_per_c(
    energy_ev: np.ndarray | float,
    cos_theta: np.ndarray | float,
    material: str | SputterMaterial,
    yield_multiplier: float = 1.0,
) -> np.ndarray | float:
    """Volumetric sputter yield in ``mm^3 / C`` (``Y_m3_per_ion / (1e-9 * e)``)."""

    vol = sputter_yield_m3_per_ion(
        energy_ev, cos_theta, material, yield_multiplier=yield_multiplier
    )
    if isinstance(vol, np.ndarray):
        return vol / MM3_PER_C_TO_M3_PER_ION
    return float(vol) / MM3_PER_C_TO_M3_PER_ION


def relativistic_kinetic_energy_ev(
    vr: np.ndarray | float,
    vt: np.ndarray | float,
    vz: np.ndarray | float,
    mass_kg: float = XENON_MASS_KG,
) -> np.ndarray | float:
    """Single-particle relativistic kinetic energy in eV matching ``warp_backend.kinetic_energy``."""

    is_scalar = (
        not isinstance(vr, np.ndarray)
        and not isinstance(vt, np.ndarray)
        and not isinstance(vz, np.ndarray)
        and np.ndim(vr) == 0
        and np.ndim(vt) == 0
        and np.ndim(vz) == 0
    )
    c2 = LIGHT_SPEED_M_PER_S * LIGHT_SPEED_M_PER_S
    v_r = np.asarray(vr, dtype=np.float64)
    v_t = np.asarray(vt, dtype=np.float64)
    v_z = np.asarray(vz, dtype=np.float64)
    speed2 = v_r * v_r + v_t * v_t + v_z * v_z
    gm1 = speed2 / c2 / (1.0 + np.sqrt(1.0 - speed2 / c2))
    ke_ev = gm1 * float(mass_kg) * c2 / EV_J
    if is_scalar:
        return float(ke_ev)
    return ke_ev


def erosion_profile_and_lifetime(
    eroded_vol_m3_per_col: np.ndarray | list[float],
    wall_radius_m: np.ndarray | list[float] | float,
    dz_m: float,
    elapsed_time_s: float,
    wall_thickness_m: float,
) -> dict[str, Any]:
    """Compute axial ceramic erosion-rate profiles and wall breakthrough lifetime.

    Supports both a constant scalar ``wall_radius_m`` (straight bore) and a
    1-D per-column ``wall_radius_m`` array (diverging/chamfered channels).
    """

    vol_col = np.asarray(eroded_vol_m3_per_col, dtype=np.float64)
    if vol_col.ndim != 1 or vol_col.size == 0:
        raise PIC2DValidationError("eroded_vol_m3_per_col must be a non-empty 1-D array")
    if not np.all(np.isfinite(vol_col)) or np.any(vol_col < 0.0):
        raise PIC2DValidationError("eroded_vol_m3_per_col must be finite and non-negative")

    nz = vol_col.size
    r_arr = np.asarray(wall_radius_m, dtype=np.float64)
    if r_arr.ndim == 0:
        r_val = float(r_arr)
        if not isfinite(r_val) or r_val <= 0.0:
            raise PIC2DValidationError("wall_radius_m must be finite and positive")
        r_col = np.full(nz, r_val, dtype=np.float64)
    elif r_arr.ndim == 1 and r_arr.size == nz:
        if not np.all(np.isfinite(r_arr)) or np.any(r_arr <= 0.0):
            raise PIC2DValidationError("wall_radius_m entries must be finite and positive")
        r_col = r_arr.copy()
    else:
        raise PIC2DValidationError(
            f"wall_radius_m must be a scalar or 1-D array of length {nz}"
        )

    dz = _validate_finite_positive("dz_m", dz_m)
    elapsed = _validate_finite_nonnegative("elapsed_time_s", elapsed_time_s)
    thickness = _validate_finite_positive("wall_thickness_m", wall_thickness_m)

    total_eroded_vol_m3 = float(np.sum(vol_col))
    if elapsed == 0.0 and total_eroded_vol_m3 > 0.0:
        raise PIC2DValidationError(
            "elapsed_time_s must be positive when eroded_vol_m3_per_col is non-zero"
        )

    area_col = 2.0 * pi * r_col * dz
    if elapsed > 0.0:
        erosion_m_s = (vol_col / area_col) / elapsed
    else:
        erosion_m_s = np.zeros(nz, dtype=np.float64)

    erosion_nm_s = erosion_m_s * NM_PER_M
    erosion_mm_khr = erosion_m_s * (MM_PER_M * SECONDS_PER_KHOUR)

    peak_col = int(np.argmax(erosion_m_s))
    peak_m_s = float(erosion_m_s[peak_col])
    peak_nm_s = float(erosion_nm_s[peak_col])
    peak_mm_khr = float(erosion_mm_khr[peak_col])
    mean_m_s = float(np.mean(erosion_m_s))
    mean_nm_s = float(np.mean(erosion_nm_s))
    mean_mm_khr = float(np.mean(erosion_mm_khr))
    lifetime_hr = (
        (thickness / peak_m_s) / SECONDS_PER_HOUR if peak_m_s > 0.0 else float("inf")
    )

    return {
        "area_m2_per_col": area_col,
        "eroded_vol_m3_per_col": vol_col.copy(),
        "erosion_m_s_per_col": erosion_m_s,
        "erosion_nm_s_per_col": erosion_nm_s,
        "erosion_mm_khr_per_col": erosion_mm_khr,
        "peak_col": peak_col,
        "peak_erosion_m_s": peak_m_s,
        "peak_erosion_nm_s": peak_nm_s,
        "peak_erosion_mm_khr": peak_mm_khr,
        "mean_erosion_m_s": mean_m_s,
        "mean_erosion_nm_s": mean_nm_s,
        "mean_erosion_mm_khr": mean_mm_khr,
        "total_eroded_vol_m3": total_eroded_vol_m3,
        "wall_thickness_m": thickness,
        "elapsed_time_s": elapsed,
        "lifetime_hr": float(lifetime_hr),
    }


def sputter_params_array(config: SputterConfig, device: Any):
    """Pack ceramic sputtering material/config parameters into a fixed float64 Warp array."""

    if wp is None:
        raise PIC2DDeviceError("NVIDIA Warp is required for sputter_params_array")
    mat = config.resolved_material()
    values = np.zeros(SP_SIZE, dtype=np.float64)
    values[SP_THRESHOLD_EV] = mat.threshold_ev
    values[SP_YIELD_SCALE] = mat.yield_scale_m3_per_ion
    values[SP_E_REF_EV] = mat.e_ref_ev
    values[SP_P_E] = mat.p_e
    values[SP_E_PEAK_EV] = mat.e_peak_ev
    values[SP_Q_E] = mat.q_e
    values[SP_F_ANGLE] = mat.f_angle
    values[SP_SIGMA_ANGLE] = mat.sigma_angle
    values[SP_YIELD_MULTIPLIER] = config.yield_multiplier
    values[SP_INCLUDE_FRONT_FACE] = 1.0 if config.include_front_face else 0.0
    return wp.array(values, dtype=wp.float64, device=device)


if wp is not None:
    from .warp_backend import F64, PARTICLE_BLOCK, kinetic_energy, padded_dim
    from .warp_see import see_impact_state_ex, see_wall_crossing

    @wp.func
    def sputter_volume_m3_wp(
        energy_ev: F64,
        cos_theta: F64,
        params: wp.array(dtype=F64),
    ) -> F64:
        """Device-side volumetric sputter yield in ``m^3 / ion`` (exact mirror of CPU formula)."""

        e_th = params[SP_THRESHOLD_EV]
        if energy_ev <= e_th:
            return F64(0.0)
        c = wp.min(cos_theta, F64(1.0))
        if c <= F64(COS_THETA_MIN):
            return F64(0.0)
        mult = params[SP_YIELD_MULTIPLIER]
        if mult <= F64(0.0):
            return F64(0.0)
        u = e_th / energy_ev
        one_minus_u = F64(1.0) - u
        y0 = (
            params[SP_YIELD_SCALE]
            * (F64(1.0) - wp.pow(u, F64(_TWO_THIRDS)))
            * one_minus_u
            * one_minus_u
            * wp.pow(energy_ev / params[SP_E_REF_EV], params[SP_P_E])
            / (F64(1.0) + wp.pow(energy_ev / params[SP_E_PEAK_EV], params[SP_Q_E]))
        )
        inv_c = F64(1.0) / c
        f_ang = wp.pow(c, -params[SP_F_ANGLE]) * wp.exp(
            -params[SP_SIGMA_ANGLE] * (inv_c - F64(1.0))
        )
        return mult * y0 * f_ang

    @wp.kernel
    def sputter_wall_impacts_kernel(
        r: wp.array(dtype=F64),
        z: wp.array(dtype=F64),
        vr: wp.array(dtype=F64),
        vt: wp.array(dtype=F64),
        vz: wp.array(dtype=F64),
        wall_hit: wp.array(dtype=wp.int32),
        slots: wp.array(dtype=wp.int32),
        slot: int,
        e_r: wp.array(dtype=F64),
        e_z: wp.array(dtype=F64),
        b_r: wp.array(dtype=F64),
        b_z: wp.array(dtype=F64),
        dr: F64,
        dz: F64,
        z_min: F64,
        nr: int,
        nz: int,
        plasma_cell: wp.array(dtype=wp.int32),
        charge: F64,
        ion_mass: F64,
        base_weight: F64,
        dt: F64,
        params: wp.array(dtype=F64),
        body_dielectric_radius_m: F64,
        eroded_vol_col: wp.array(dtype=F64),
        sputter_impacts_col: wp.array(dtype=F64),
        flag_bound: int,
        charge_state: wp.array(dtype=wp.int32),
        has_charge_state: int,
        weight_mult: wp.array(dtype=F64),
        weighted: int,
        phi_arr: wp.array(dtype=F64),
        fold_map: wp.array(dtype=wp.int32),
        ec_gather: int,
        shape_order: int,
        pusher_mode: int,
        clear_flag: int,
    ):
        """Tally ceramic wall sputtering erosion per axial column on flagged ion impacts."""

        p = wp.tid()
        active = 0
        if p < flag_bound:
            if p < slots[slot]:
                if wall_hit[p] != 0:
                    active = 1
        if active != 0:
            if clear_flag != 0:
                wall_hit[p] = 0
            q_int = 1
            if has_charge_state != 0:
                q_int = wp.max(charge_state[p], 1)
            q_eff = charge * F64(q_int)
            state7 = see_impact_state_ex(
                p,
                r,
                z,
                vr,
                vt,
                vz,
                e_r,
                e_z,
                b_r,
                b_z,
                phi_arr,
                fold_map,
                ec_gather,
                shape_order,
                pusher_mode,
                dr,
                dz,
                z_min,
                nr,
                nz,
                q_eff,
                ion_mass,
                dt,
            )
            r_new = state7[0]
            z_new = state7[1]
            if r_new < body_dielectric_radius_m:
                crossing = see_wall_crossing(
                    r[p], z[p], r_new, z_new, dr, dz, z_min, nr, nz, plasma_cell
                )
                hit_code = int(crossing[2])
                count_wall = 0
                if hit_code == NORMAL_MINUS_R or hit_code == NORMAL_PLUS_R:
                    count_wall = 1
                elif params[SP_INCLUDE_FRONT_FACE] > F64(0.5):
                    if hit_code == NORMAL_PLUS_Z or hit_code == NORMAL_MINUS_Z:
                        count_wall = 1
                if count_wall != 0:
                    vr_new = state7[2]
                    vt_new = state7[3]
                    vz_new = state7[4]
                    speed2 = vr_new * vr_new + vt_new * vt_new + vz_new * vz_new
                    speed = wp.sqrt(speed2)
                    v_normal = vz_new
                    if hit_code == NORMAL_MINUS_R or hit_code == NORMAL_PLUS_R:
                        v_normal = vr_new
                    cos_theta = F64(1.0)
                    if speed > F64(0.0):
                        cos_theta = wp.clamp(wp.abs(v_normal) / speed, F64(0.0), F64(1.0))
                    energy_ev = kinetic_energy(vr_new, vt_new, vz_new, ion_mass) / F64(EV_J)
                    vol_m3 = sputter_volume_m3_wp(energy_ev, cos_theta, params)
                    w_mult = weight_mult[p] if weighted != 0 else F64(1.0)
                    col = wp.clamp(int(wp.floor((z_new - z_min) / dz)), 0, nz - 1)
                    if vol_m3 > F64(0.0):
                        wp.atomic_add(eroded_vol_col, col, base_weight * w_mult * vol_m3)
                    wp.atomic_add(sputter_impacts_col, col, w_mult)

    class WarpSputterStage:
        """Device-side ceramic sputtering tally stage (CPU or CUDA, graph-capturable)."""

        def __init__(
            self,
            config: SputterConfig,
            nz: int,
            device: Any,
            *,
            body_dielectric_radius_m: float | None = None,
        ) -> None:
            if isinstance(nz, bool) or not isinstance(nz, int) or nz < 1:
                raise PIC2DValidationError("nz must be a positive integer")
            if body_dielectric_radius_m is not None:
                _validate_finite_positive("body_dielectric_radius_m", body_dielectric_radius_m)
            self.config = config
            self.nz = int(nz)
            self.device = device
            self.body_dielectric_radius_m = (
                1.0e30 if body_dielectric_radius_m is None else float(body_dielectric_radius_m)
            )
            self.d_params = sputter_params_array(config, device)
            self.d_eroded_vol_col = wp.zeros(self.nz, dtype=wp.float64, device=device)
            self.d_sputter_impacts_col = wp.zeros(self.nz, dtype=wp.float64, device=device)
            # Pre-allocated 1-element dummy arrays so .launch() never allocates inside CUDA graphs.
            self._dummy_i32 = wp.ones(1, dtype=wp.int32, device=device)
            self._dummy_f64 = wp.ones(1, dtype=wp.float64, device=device)

        def reset(self) -> None:
            """Zero accumulated eroded volume and impact counters on device."""

            self.d_eroded_vol_col.zero_()
            self.d_sputter_impacts_col.zero_()

        def launch(
            self,
            *,
            r: Any,
            z: Any,
            vr: Any,
            vt: Any,
            vz: Any,
            wall_hit: Any,
            slots: Any,
            slot: int,
            dim: int,
            e_r: Any,
            e_z: Any,
            b_r: Any,
            b_z: Any,
            dr: float,
            dz: float,
            z_min: float,
            nr: int,
            plasma_cell: Any,
            charge: float,
            ion_mass: float,
            base_weight: float,
            dt: float,
            charge_state: Any | None = None,
            weight_mult: Any | None = None,
            weighted: bool = False,
            phi_arr: Any | None = None,
            fold_map: Any | None = None,
            ec_gather: int = 0,
            shape_order: int = 1,
            pusher_mode: int = 0,
            clear_flag: int = 0,
            body_dielectric_radius_m: float | None = None,
        ) -> None:
            """Launch ``sputter_wall_impacts_kernel`` on flagged ion slots."""

            if not self.config.enabled or dim <= 0:
                return
            has_q = 1 if charge_state is not None else 0
            q_arr = charge_state if charge_state is not None else self._dummy_i32
            use_w = 1 if (weighted and weight_mult is not None) else 0
            w_arr = weight_mult if weight_mult is not None else self._dummy_f64
            phi = phi_arr if phi_arr is not None else self._dummy_f64
            fmap = fold_map if fold_map is not None else self._dummy_i32
            body_r = (
                self.body_dielectric_radius_m
                if body_dielectric_radius_m is None
                else float(body_dielectric_radius_m)
            )
            wp.launch(
                sputter_wall_impacts_kernel,
                dim=padded_dim(int(dim), PARTICLE_BLOCK),
                block_dim=PARTICLE_BLOCK,
                inputs=[
                    r,
                    z,
                    vr,
                    vt,
                    vz,
                    wall_hit,
                    slots,
                    int(slot),
                    e_r,
                    e_z,
                    b_r,
                    b_z,
                    float(dr),
                    float(dz),
                    float(z_min),
                    int(nr),
                    self.nz,
                    plasma_cell,
                    float(charge),
                    float(ion_mass),
                    float(base_weight),
                    float(dt),
                    self.d_params,
                    body_r,
                    self.d_eroded_vol_col,
                    self.d_sputter_impacts_col,
                    int(dim),
                    q_arr,
                    has_q,
                    w_arr,
                    use_w,
                    phi,
                    fmap,
                    int(ec_gather),
                    int(shape_order),
                    int(pusher_mode),
                    int(clear_flag),
                ],
                device=self.device,
            )

        def summary_cpu(
            self,
            wall_radius_m: np.ndarray | list[float] | float,
            dz_m: float,
            elapsed_time_s: float,
        ) -> dict[str, Any]:
            """Download per-column tallies and compute erosion profile and lifetime."""

            eroded_vol = np.asarray(self.d_eroded_vol_col.numpy(), dtype=np.float64)
            impacts = np.asarray(self.d_sputter_impacts_col.numpy(), dtype=np.float64)
            summary = erosion_profile_and_lifetime(
                eroded_vol,
                wall_radius_m,
                dz_m,
                elapsed_time_s,
                self.config.wall_thickness_m,
            )
            summary["material"] = self.config.resolved_material().name
            summary["sputter_impacts_per_col"] = impacts
            summary["total_sputter_impacts"] = float(np.sum(impacts))
            return summary


__all__ = [
    "COS_THETA_MIN",
    "GRAZING_CUTOFF_DEG",
    "MM3_PER_C_TO_M3_PER_ION",
    "SPUTTER_MATERIALS",
    "SP_E_PEAK_EV",
    "SP_E_REF_EV",
    "SP_F_ANGLE",
    "SP_INCLUDE_FRONT_FACE",
    "SP_P_E",
    "SP_Q_E",
    "SP_SIGMA_ANGLE",
    "SP_SIZE",
    "SP_THRESHOLD_EV",
    "SP_YIELD_MULTIPLIER",
    "SP_YIELD_SCALE",
    "SputterConfig",
    "SputterMaterial",
    "erosion_profile_and_lifetime",
    "relativistic_kinetic_energy_ev",
    "resolve_sputter_material",
    "sputter_params_array",
    "sputter_yield_m3_per_ion",
    "sputter_yield_mm3_per_c",
    "yamamura_angular_factor",
]

if wp is not None:
    __all__.extend(
        [
            "WarpSputterStage",
            "sputter_volume_m3_wp",
            "sputter_wall_impacts_kernel",
        ]
    )
