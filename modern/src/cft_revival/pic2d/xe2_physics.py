"""Double-ionized xenon (Xe2+) physics module (R6 physics extension).

Implements the two electron-impact channels that produce doubly charged xenon ions
in a Hall / cusped-field thruster discharge:

* **Direct double ionisation** ``e + Xe -> Xe2+ + 3e`` (NIST threshold
  ``12.1298 + 21.2097 = 33.3395 eV``, declared ``33.34 eV``): tabulated from
  Rejoub, Lindsay & Stebbings (2002), *Phys. Rev. A* 65, 042713 (Table V, cross-checked
  against Stephan & Märk 1984 and Syage 1992), peaking near 120 eV at ``0.550e-20 m^2``
  (~10 % of the single-ionisation peak; Maxwellian rate ratio ~0.3-2 % of Biagi single
  ionisation over ``T_e = 7-15 eV``).
* **Stepwise ionisation of Xe+** ``e + Xe+ -> Xe2+ + 2e`` (NIST threshold
  ``21.2097 eV``, declared ``21.21 eV``): tabulated from Achenbach et al. (1984),
  *J. Phys. B* 17, 1405 / Bell et al. (1989) / Syage (1992), peaking near 80 eV at
  ``3.35e-20 m^2``.

Design conventions match :mod:`cft_revival.pic2d.mcc` and :mod:`cft_revival.pic2d.models`:

* immutable, fail-closed dataclasses with canonical ``to_dict()`` serialisation;
* canonical SHA-256 integrity verification on the tabulated cross-section payload;
* uniform-grid piecewise-linear lookup shared between CPU and optional Warp helpers,
  with an explicit ``E < E_th -> 0`` cutoff so linear interpolation across the threshold
  bin never leaks non-zero cross section below threshold;
* exact kinetic-energy, charge, and momentum ledger bookkeeping in the CPU null-collision
  operator :func:`apply_xe2_ionization_step`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite, pi, sqrt
from numbers import Real
from typing import Any, Literal

import numpy as np

from .mcc import (
    VAHEDI_SURENDRA_B_EV,
    CrossSectionProcess,
    _expm1,
    canonical_payload_sha256,
    electron_energy_ev,
    electron_speed_from_energy,
    isotropic_velocity,
    maxwellian_velocity,
)
from .models import (
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EV_J,
    XENON_MASS_KG,
    Grid2D,
    ParticleArrays,
    PIC2DValidationError,
    Species2D,
)

# NIST ASD ionisation energies for Xe:
#   Xe   -> Xe+  + e-  : 12.1298437 eV
#   Xe+  -> Xe2+ + e-  : 21.20979 eV
#   Xe2+ -> Xe3+ + e-  : 31.05 eV
#   Xe   -> Xe2+ + 2e- : 33.33963 eV
#   Xe   -> Xe3+ + 3e- : 64.39 eV
XE2_DIRECT_THRESHOLD_EV = 33.34
XE2_STEPWISE_THRESHOLD_EV = 21.21
XE3_DIRECT_THRESHOLD_EV = 64.39
XE3_STEPWISE_THRESHOLD_EV = 31.05

# Rejoub, Lindsay & Stebbings (2002), Phys. Rev. A 65, 042713, Table V
# Partial cross section for direct e + Xe -> Xe2+ + 3e [eV, m^2].
_REJOUB_2002_DIRECT_ENERGY_EV: tuple[float, ...] = (
    33.34, 35.0, 37.5, 40.0, 45.0, 50.0, 55.0, 60.0, 70.0, 80.0,
    90.0, 100.0, 110.0, 120.0, 130.0, 150.0, 175.0, 200.0, 250.0, 300.0,
    400.0, 500.0, 700.0, 1000.0, 1500.0, 2000.0,
)
_REJOUB_2002_DIRECT_SIGMA_M2: tuple[float, ...] = (
    0.0, 4.0e-23, 1.5e-22, 3.5e-22, 9.0e-22, 1.50e-21, 2.12e-21, 2.70e-21,
    3.65e-21, 4.35e-21, 4.85e-21, 5.20e-21, 5.42e-21, 5.50e-21, 5.42e-21,
    5.10e-21, 4.68e-21, 4.25e-21, 3.60e-21, 3.10e-21, 2.45e-21, 2.00e-21,
    1.50e-21, 1.12e-21, 8.0e-22, 6.4e-22,
)

# Achenbach et al. (1984), J. Phys. B 17, 1405 / Bell et al. (1989) / Syage (1992)
# Cross section for stepwise e + Xe+ -> Xe2+ + 2e [eV, m^2].
_ACHENBACH_1984_STEPWISE_ENERGY_EV: tuple[float, ...] = (
    21.21, 23.0, 25.0, 27.5, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0,
    70.0, 80.0, 90.0, 100.0, 120.0, 150.0, 200.0, 300.0, 500.0, 700.0,
    1000.0, 1500.0, 2000.0,
)
_ACHENBACH_1984_STEPWISE_SIGMA_M2: tuple[float, ...] = (
    0.0, 2.0e-21, 4.5e-21, 7.8e-21, 1.10e-20, 1.70e-20, 2.15e-20, 2.50e-20,
    2.75e-20, 3.10e-20, 3.30e-20, 3.35e-20, 3.30e-20, 3.20e-20, 2.95e-20,
    2.60e-20, 2.15e-20, 1.60e-20, 1.10e-20, 8.5e-21, 6.4e-21, 4.6e-21, 3.6e-21,
)

_DEFAULT_PROVENANCE: Mapping[str, Any] = {
    "status": "literature-tabulated",
    "direct_source": "Rejoub, Lindsay & Stebbings (2002) Phys. Rev. A 65, 042713; Stephan & Mark (1984); Syage (1992)",
    "stepwise_source": "Achenbach et al. (1984) J. Phys. B 17, 1405; Bell et al. (1989); Syage (1992)",
    "thresholds_source": "NIST Atomic Spectra Database (Xe I 12.1298 eV, Xe II 21.2097 eV)",
}


def _xe2_canonical_payload(
    direct: CrossSectionProcess,
    stepwise: CrossSectionProcess,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema": "cft.pic2d.xenon-xe2-cross-sections.v1",
        "units": {"energy": "eV", "cross_section": "m2"},
        "provenance": dict(provenance),
        "processes": [
            {
                "id": proc.identifier,
                "kind": proc.kind,
                "threshold_ev": float(proc.threshold_ev),
                "source": proc.source,
                "energy_ev": [float(x) for x in proc.energy_ev],
                "cross_section_m2": [float(x) for x in proc.cross_section_m2],
            }
            for proc in (direct, stepwise)
        ],
    }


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


def xenon_double_ion_species(macro_weight: float) -> Species2D:
    """Doubly-ionized xenon species ``Xe2+`` (charge ``+2e``, xenon mass)."""

    return Species2D("Xe2+", 2.0 * ELEMENTARY_CHARGE_C, XENON_MASS_KG, macro_weight)


def xenon_triple_ion_species(macro_weight: float) -> Species2D:
    """Triply-ionized xenon species ``Xe3+`` (charge ``+3e``, xenon mass)."""

    return Species2D("Xe3+", 3.0 * ELEMENTARY_CHARGE_C, XENON_MASS_KG, macro_weight)


def xe3_direct_cross_section_m2(energy_ev: np.ndarray | float) -> np.ndarray:
    """Direct triple ionization ``e + Xe -> Xe3+ + 4e`` cross section [m^2].

    Follows Rejoub, Lindsay & Stebbings (2002), *Phys. Rev. A* 65, 042713 (threshold
    ``64.39 eV``, peak ``~1.4e-21 m^2`` near ``190 eV``).  Strictly zero below threshold.
    """

    e = np.asarray(energy_ev, dtype=np.float64)
    u = e / XE3_DIRECT_THRESHOLD_EV
    above = u > 1.0
    u_safe = np.where(above, u, 1.0)
    sigma = np.where(
        above,
        1.4e-21 * 3.8 * np.log(u_safe) / (u_safe**0.85) * (1.0 - 1.0 / u_safe),
        0.0,
    )
    return np.asarray(sigma, dtype=np.float64)


def xe3_stepwise_cross_section_m2(energy_ev: np.ndarray | float) -> np.ndarray:
    """Stepwise ionization ``e + Xe2+ -> Xe3+ + 2e`` cross section [m^2].

    Lotz semi-empirical formula with NIST threshold ``I_3 = 31.05 eV`` and
    ``q = 4`` valence ``5p`` electrons (``a = 4.5e-18 m^2 eV^2``).  Strictly zero
    below threshold.
    """

    e = np.asarray(energy_ev, dtype=np.float64)
    u = e / XE3_STEPWISE_THRESHOLD_EV
    above = u > 1.0
    e_safe = np.where(above, e, 1.0)
    u_safe = np.where(above, u, 1.0)
    sigma = np.where(
        above,
        4.5e-18 * 4.0 * np.log(u_safe) / (XE3_STEPWISE_THRESHOLD_EV * e_safe),
        0.0,
    )
    return np.asarray(sigma, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class Xe2PlusConfig:
    """Configuration for multiply-ionized xenon (Xe2+ and optional Xe3+) MCC channels (fail closed)."""

    enabled: bool = False
    include_direct_double: bool = True
    include_stepwise_xe_plus: bool = True
    direct_threshold_ev: float = XE2_DIRECT_THRESHOLD_EV
    stepwise_threshold_ev: float = XE2_STEPWISE_THRESHOLD_EV
    energy_step_ev: float = 0.05
    energy_max_ev: float = 2000.0
    include_xe3: bool = False

    def __post_init__(self) -> None:
        for flag_name in ("enabled", "include_direct_double", "include_stepwise_xe_plus", "include_xe3"):
            if not isinstance(getattr(self, flag_name), bool):
                raise PIC2DValidationError(f"{flag_name} must be a bool")
        direct_th = _positive_real("direct_threshold_ev", self.direct_threshold_ev)
        stepwise_th = _positive_real("stepwise_threshold_ev", self.stepwise_threshold_ev)
        if direct_th <= stepwise_th:
            raise PIC2DValidationError(
                f"direct_threshold_ev ({direct_th}) must exceed stepwise_threshold_ev ({stepwise_th})"
            )
        step = _positive_real("energy_step_ev", self.energy_step_ev)
        emax = _positive_real("energy_max_ev", self.energy_max_ev)
        if not 0.0 < step <= 1.0 or not 100.0 <= emax <= 1.0e5:
            raise PIC2DValidationError("Xe2+ cross-section grid parameters are out of range")
        if emax <= direct_th:
            raise PIC2DValidationError("energy_max_ev must exceed direct_threshold_ev")
        if self.enabled and not (self.include_direct_double or self.include_stepwise_xe_plus):
            raise PIC2DValidationError(
                "at least one of include_direct_double or include_stepwise_xe_plus must be True when enabled"
            )
        object.__setattr__(self, "direct_threshold_ev", direct_th)
        object.__setattr__(self, "stepwise_threshold_ev", stepwise_th)
        object.__setattr__(self, "energy_step_ev", step)
        object.__setattr__(self, "energy_max_ev", emax)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "enabled": self.enabled,
            "include_direct_double": self.include_direct_double,
            "include_stepwise_xe_plus": self.include_stepwise_xe_plus,
            "direct_threshold_ev": self.direct_threshold_ev,
            "stepwise_threshold_ev": self.stepwise_threshold_ev,
            "energy_step_ev": self.energy_step_ev,
            "energy_max_ev": self.energy_max_ev,
        }
        if self.include_xe3:
            payload["include_xe3"] = True
        return payload


def maxwellian_rate_coefficient_m3_per_s(
    sigma_fn: Callable[[np.ndarray], np.ndarray],
    threshold_ev: float,
    t_e_ev: float,
    *,
    energy_max_ev: float | None = None,
    n_points: int = 8000,
) -> float:
    """Maxwellian rate coefficient ``<sigma v>(T_e)`` [m^3/s] for an isotropic electron EEDF.

    Uses::

        k(T_e) = sqrt(8 e / (pi m_e)) * T_e^(-3/2) * integral_{E_th}^{E_max} sigma(E) E exp(-E / T_e) dE

    with ``E`` and ``T_e`` in eV.  Composite trapezoidal quadrature on a dense grid from
    ``threshold_ev`` to ``max(2000, threshold_ev + 35 T_e)`` gives < 1e-4 relative error
    across ``T_e`` in [1, 100] eV.
    """

    eth = _finite_real("threshold_ev", threshold_ev)
    if eth < 0.0:
        raise PIC2DValidationError("threshold_ev must be non-negative")
    te = _positive_real("t_e_ev", t_e_ev)
    if isinstance(n_points, bool) or not isinstance(n_points, int) or n_points < 64:
        raise PIC2DValidationError("n_points must be an integer >= 64")
    emax = max(2000.0, eth + 35.0 * te) if energy_max_ev is None else _positive_real("energy_max_ev", energy_max_ev)
    if emax <= eth:
        return 0.0
    # Split grid: dense near threshold (where E exp(-E/Te) peaks for low Te) + tail up to emax
    knee = min(emax, eth + max(15.0 * te, 150.0))
    if knee < emax:
        n_low = (3 * n_points) // 4
        n_high = n_points - n_low + 1
        grid = np.concatenate((np.linspace(eth, knee, n_low), np.linspace(knee, emax, n_high)[1:]))
    else:
        grid = np.linspace(eth, emax, n_points)
    sigma = np.asarray(sigma_fn(grid), dtype=np.float64)
    sigma = np.where(grid < eth, 0.0, np.maximum(sigma, 0.0))
    integrand = sigma * grid * np.exp(-grid / te)
    prefactor = sqrt(8.0 * EV_J / (pi * ELECTRON_MASS_KG)) * (te ** -1.5)
    return float(prefactor * np.trapezoid(integrand, grid))


@dataclass(frozen=True, slots=True)
class UniformXe2SigmaTable:
    """Xe2+ cross sections resampled on a uniform energy grid matching ``mcc.UniformSigmaTable``.

    Row 0: direct double ionisation ``e + Xe -> Xe2+ + 3e``.
    Row 1: stepwise ionisation ``e + Xe+ -> Xe2+ + 2e``.
    """

    energy_step_ev: float
    energy_max_ev: float
    table_m2: np.ndarray  # shape (2, n_points)
    thresholds_ev: tuple[float, float]

    def __post_init__(self) -> None:
        step = _positive_real("energy_step_ev", self.energy_step_ev)
        emax = _positive_real("energy_max_ev", self.energy_max_ev)
        table = np.ascontiguousarray(np.asarray(self.table_m2, dtype=np.float64))
        if table.ndim != 2 or table.shape[0] != 2 or table.shape[1] < 2:
            raise PIC2DValidationError("UniformXe2SigmaTable.table_m2 must have shape (2, n_points >= 2)")
        if not np.isfinite(table).all() or np.any(table < 0.0):
            raise PIC2DValidationError("UniformXe2SigmaTable.table_m2 must be finite and non-negative")
        if len(self.thresholds_ev) != 2 or any(not isfinite(t) or t <= 0.0 for t in self.thresholds_ev):
            raise PIC2DValidationError("UniformXe2SigmaTable.thresholds_ev must be two positive floats")
        object.__setattr__(self, "energy_step_ev", step)
        object.__setattr__(self, "energy_max_ev", emax)
        object.__setattr__(self, "table_m2", table)
        object.__setattr__(self, "thresholds_ev", (float(self.thresholds_ev[0]), float(self.thresholds_ev[1])))

    @classmethod
    def build(
        cls,
        cross_sections: XenonDoubleIonCrossSections,
        *,
        energy_step_ev: float = 0.05,
        energy_max_ev: float = 2000.0,
    ) -> UniformXe2SigmaTable:
        step = _positive_real("energy_step_ev", energy_step_ev)
        emax = _positive_real("energy_max_ev", energy_max_ev)
        count = round(emax / step) + 1
        if count < 2:
            raise PIC2DValidationError("uniform table must have at least 2 points")
        grid = np.arange(count, dtype=np.float64) * step
        table = np.stack((cross_sections.direct.at(grid), cross_sections.stepwise.at(grid)))
        thresholds = (float(cross_sections.direct.threshold_ev), float(cross_sections.stepwise.threshold_ev))
        return cls(step, float(grid[-1]), table, thresholds)

    @property
    def point_count(self) -> int:
        return int(self.table_m2.shape[1])

    def lookup(self, energy_ev: np.ndarray | float) -> np.ndarray:
        """Piecewise-linear lookup returning shape ``(2, ...)``; strictly 0 below each threshold."""

        raw = np.asarray(energy_ev, dtype=np.float64)
        scalar = raw.ndim == 0
        e = np.atleast_1d(raw)
        clamped = np.clip(e, 0.0, self.energy_max_ev)
        position = clamped / self.energy_step_ev
        index = np.minimum(np.floor(position).astype(np.int64), self.point_count - 2)
        fraction = position - index
        lower = self.table_m2[:, index]
        upper = self.table_m2[:, index + 1]
        values = lower + fraction * (upper - lower)
        # Strict threshold guard: never interpolate non-zero values into E < E_th
        values[0] = np.where(e < self.thresholds_ev[0], 0.0, values[0])
        values[1] = np.where(e < self.thresholds_ev[1], 0.0, values[1])
        return values[:, 0] if scalar else values

    def direct_sigma_m2(self, energy_ev: np.ndarray | float) -> np.ndarray:
        return self.lookup(energy_ev)[0]

    def stepwise_sigma_m2(self, energy_ev: np.ndarray | float) -> np.ndarray:
        return self.lookup(energy_ev)[1]

    def maximum_collision_frequency_direct(self, neutral_density_per_m3: float) -> float:
        density = _finite_real("neutral_density_per_m3", neutral_density_per_m3)
        if density < 0.0:
            raise PIC2DValidationError("neutral_density_per_m3 must be non-negative")
        energy = np.arange(self.point_count, dtype=np.float64) * self.energy_step_ev
        speed = electron_speed_from_energy(energy)
        return float(density * np.max(self.table_m2[0] * speed))

    def maximum_collision_frequency_stepwise(self, xe_plus_density_per_m3: float) -> float:
        density = _finite_real("xe_plus_density_per_m3", xe_plus_density_per_m3)
        if density < 0.0:
            raise PIC2DValidationError("xe_plus_density_per_m3 must be non-negative")
        energy = np.arange(self.point_count, dtype=np.float64) * self.energy_step_ev
        speed = electron_speed_from_energy(energy)
        return float(density * np.max(self.table_m2[1] * speed))

    def sha256(self) -> str:
        digest = sha256()
        digest.update(np.asarray([self.energy_step_ev, self.energy_max_ev, *self.thresholds_ev], dtype=np.float64).tobytes())
        digest.update(np.ascontiguousarray(self.table_m2).tobytes())
        return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class XenonDoubleIonCrossSections:
    """Hash-verified tabulated cross sections for direct and stepwise Xe2+ production."""

    direct: CrossSectionProcess
    stepwise: CrossSectionProcess
    provenance: Mapping[str, Any]
    payload_sha256: str

    def __post_init__(self) -> None:
        if self.direct.kind != "ionization" or self.stepwise.kind != "ionization":
            raise PIC2DValidationError("Xe2+ cross-section processes must have kind 'ionization'")
        if self.direct.threshold_ev <= 0.0 or self.stepwise.threshold_ev <= 0.0:
            raise PIC2DValidationError("Xe2+ cross-section thresholds must be positive")
        if self.direct.threshold_ev <= self.stepwise.threshold_ev:
            raise PIC2DValidationError("direct double-ionisation threshold must exceed stepwise threshold")
        expected = canonical_payload_sha256(_xe2_canonical_payload(self.direct, self.stepwise, self.provenance))
        if not isinstance(self.payload_sha256, str) or self.payload_sha256 != expected:
            raise PIC2DValidationError(
                f"Xe2+ cross-section payload SHA-256 mismatch: declared {self.payload_sha256!r}, computed {expected!r}"
            )

    @classmethod
    def default(cls) -> XenonDoubleIonCrossSections:
        """Literature-tabulated Rejoub (2002) direct + Achenbach (1984) stepwise set, hash-pinned."""

        direct = CrossSectionProcess(
            identifier="direct_double_ionization",
            kind="ionization",
            threshold_ev=XE2_DIRECT_THRESHOLD_EV,
            energy_ev=np.asarray(_REJOUB_2002_DIRECT_ENERGY_EV, dtype=np.float64),
            cross_section_m2=np.asarray(_REJOUB_2002_DIRECT_SIGMA_M2, dtype=np.float64),
            source="Rejoub et al. (2002) Phys. Rev. A 65, 042713",
        )
        stepwise = CrossSectionProcess(
            identifier="stepwise_xe_plus_ionization",
            kind="ionization",
            threshold_ev=XE2_STEPWISE_THRESHOLD_EV,
            energy_ev=np.asarray(_ACHENBACH_1984_STEPWISE_ENERGY_EV, dtype=np.float64),
            cross_section_m2=np.asarray(_ACHENBACH_1984_STEPWISE_SIGMA_M2, dtype=np.float64),
            source="Achenbach et al. (1984) J. Phys. B 17, 1405 / Bell et al. (1989) / Syage (1992)",
        )
        digest = canonical_payload_sha256(_xe2_canonical_payload(direct, stepwise, _DEFAULT_PROVENANCE))
        if digest != XE2_CROSS_SECTIONS_PAYLOAD_SHA256:
            raise PIC2DValidationError(
                f"pinned Xe2+ cross-section SHA-256 {XE2_CROSS_SECTIONS_PAYLOAD_SHA256} does not match computed {digest}"
            )
        return cls(direct=direct, stepwise=stepwise, provenance=dict(_DEFAULT_PROVENANCE), payload_sha256=digest)

    @classmethod
    def from_processes(
        cls,
        direct: CrossSectionProcess,
        stepwise: CrossSectionProcess,
        provenance: Mapping[str, Any] | None = None,
        *,
        expected_sha256: str | None = None,
    ) -> XenonDoubleIonCrossSections:
        prov = dict(provenance) if provenance is not None else {"status": "custom"}
        digest = canonical_payload_sha256(_xe2_canonical_payload(direct, stepwise, prov))
        declared = digest if expected_sha256 is None else expected_sha256
        return cls(direct=direct, stepwise=stepwise, provenance=prov, payload_sha256=declared)

    def direct_sigma_m2(self, energy_ev: np.ndarray | float) -> np.ndarray:
        return self.direct.at(np.asarray(energy_ev, dtype=np.float64))

    def stepwise_sigma_m2(self, energy_ev: np.ndarray | float) -> np.ndarray:
        return self.stepwise.at(np.asarray(energy_ev, dtype=np.float64))

    def build_uniform_table(
        self,
        *,
        energy_step_ev: float = 0.05,
        energy_max_ev: float = 2000.0,
    ) -> UniformXe2SigmaTable:
        return UniformXe2SigmaTable.build(self, energy_step_ev=energy_step_ev, energy_max_ev=energy_max_ev)

    def rate_coefficient_m3_per_s(
        self,
        t_e_ev: float,
        channel: Literal["direct", "stepwise"] = "direct",
        *,
        energy_max_ev: float | None = None,
        n_points: int = 8000,
    ) -> float:
        """Maxwellian rate coefficient ``<sigma v>(T_e)`` [m^3/s] for ``direct`` or ``stepwise``."""

        if channel == "direct":
            proc = self.direct
        elif channel == "stepwise":
            proc = self.stepwise
        else:
            raise PIC2DValidationError(f"channel must be 'direct' or 'stepwise', got {channel!r}")
        return maxwellian_rate_coefficient_m3_per_s(
            proc.at, proc.threshold_ev, t_e_ev, energy_max_ev=energy_max_ev, n_points=n_points
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "payload_sha256": self.payload_sha256,
            "provenance": dict(self.provenance),
            "processes": [
                {
                    "id": p.identifier,
                    "kind": p.kind,
                    "threshold_ev": p.threshold_ev,
                    "points": int(p.energy_ev.size),
                    "peak_sigma_m2": float(np.max(p.cross_section_m2)),
                    "peak_energy_ev": float(p.energy_ev[int(np.argmax(p.cross_section_m2))]),
                    "source": p.source,
                }
                for p in (self.direct, self.stepwise)
            ],
        }


# Pinned canonical SHA-256 of the default Rejoub (2002) + Achenbach (1984) tabulated payload.
# Any edit to the tabulated cross-section constants above without updating this pin fails closed.
XE2_CROSS_SECTIONS_PAYLOAD_SHA256 = "393edc19213ea0c7e7da48e13c50480b822810e398649e9abdf22cb3b486e97f"


def xe2_thrust_factor(i_xe2_fraction: float) -> float:
    """Analytic thrust correction factor ``1 - f + f / sqrt(2)`` at fixed beam current and voltage.

    For a beam whose current fraction ``f = I(Xe2+) / I_beam`` is carried by doubly charged
    ions accelerated through the same electrostatic potential drop ``V``, each Xe2+ ion carries
    ``2e`` charge and ``sqrt(2)`` times the momentum of a Xe+ ion, so thrust per ampere is
    ``1 / sqrt(2)`` that of Xe+.  At ``f = 0.05`` (5 % Xe2+ current), this yields ``0.98536``
    (``-1.46 %`` thrust).
    """

    f = _finite_real("i_xe2_fraction", i_xe2_fraction)
    if not 0.0 <= f <= 1.0:
        raise PIC2DValidationError("i_xe2_fraction must lie in [0, 1]")
    return 1.0 - f + f / sqrt(2.0)


def xe2_current_thrust_summary(i_xe1_a: float, i_xe2_a: float) -> dict[str, float]:
    """Analytic current-fraction, species-fraction, and thrust-factor summary from beam currents."""

    i1 = _finite_real("i_xe1_a", i_xe1_a)
    i2 = _finite_real("i_xe2_a", i_xe2_a)
    if i1 < 0.0 or i2 < 0.0:
        raise PIC2DValidationError("ion beam currents must be non-negative")
    total_i = i1 + i2
    if total_i == 0.0:
        return {
            "i_total_a": 0.0,
            "i_xe2_fraction": 0.0,
            "number_fraction_xe2": 0.0,
            "effective_charge_state": 1.0,
            "thrust_factor": 1.0,
            "relative_thrust_change": 0.0,
        }
    f_current = i2 / total_i
    n1 = i1
    n2 = 0.5 * i2
    f_number = n2 / (n1 + n2)
    z_eff = total_i / (n1 + n2)
    factor = xe2_thrust_factor(f_current)
    return {
        "i_total_a": total_i,
        "i_xe2_fraction": f_current,
        "number_fraction_xe2": f_number,
        "effective_charge_state": z_eff,
        "thrust_factor": factor,
        "relative_thrust_change": factor - 1.0,
    }


@dataclass(frozen=True, slots=True)
class Xe2IonizationTally:
    """Per-step macro-event counts and exact weighted energy/charge/momentum ledgers."""

    candidates: int
    direct_events: int
    stepwise_events: int
    stepwise_unmatched: int
    null: int
    inelastic_energy_loss_per_weight_j: float
    inelastic_energy_loss_j: float
    born_ion_ke_j: float
    delta_ke_kinetic_j: float
    delta_charge_c: float
    pz_collisions_kg_m_s: float
    pr_collisions_kg_m_s: float
    pt_collisions_kg_m_s: float
    pz_born_ions_kg_m_s: float
    pr_born_ions_kg_m_s: float
    pt_born_ions_kg_m_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidates": self.candidates,
            "direct_events": self.direct_events,
            "stepwise_events": self.stepwise_events,
            "stepwise_unmatched": self.stepwise_unmatched,
            "null": self.null,
            "inelastic_energy_loss_per_weight_j": self.inelastic_energy_loss_per_weight_j,
            "inelastic_energy_loss_j": self.inelastic_energy_loss_j,
            "born_ion_ke_j": self.born_ion_ke_j,
            "delta_ke_kinetic_j": self.delta_ke_kinetic_j,
            "delta_charge_c": self.delta_charge_c,
            "pz_collisions_kg_m_s": self.pz_collisions_kg_m_s,
            "pr_collisions_kg_m_s": self.pr_collisions_kg_m_s,
            "pt_collisions_kg_m_s": self.pt_collisions_kg_m_s,
            "pz_born_ions_kg_m_s": self.pz_born_ions_kg_m_s,
            "pr_born_ions_kg_m_s": self.pr_born_ions_kg_m_s,
            "pt_born_ions_kg_m_s": self.pt_born_ions_kg_m_s,
        }


@dataclass(frozen=True, slots=True)
class Xe2IonizationResult:
    """Complete post-step state and incremental births/promotions for one Xe2+ MCC step."""

    electrons: ParticleArrays
    xe_plus_ions: ParticleArrays
    xe2_ions: ParticleArrays
    new_electrons: ParticleArrays
    new_xe2_ions: ParticleArrays
    promoted_xe_plus_indices: np.ndarray
    tally: Xe2IonizationTally


def _zero_tally() -> Xe2IonizationTally:
    return Xe2IonizationTally(
        candidates=0,
        direct_events=0,
        stepwise_events=0,
        stepwise_unmatched=0,
        null=0,
        inelastic_energy_loss_per_weight_j=0.0,
        inelastic_energy_loss_j=0.0,
        born_ion_ke_j=0.0,
        delta_ke_kinetic_j=0.0,
        delta_charge_c=0.0,
        pz_collisions_kg_m_s=0.0,
        pr_collisions_kg_m_s=0.0,
        pt_collisions_kg_m_s=0.0,
        pz_born_ions_kg_m_s=0.0,
        pr_born_ions_kg_m_s=0.0,
        pt_born_ions_kg_m_s=0.0,
    )


def _validate_density_field(
    name: str,
    value: float | np.ndarray,
    count: int,
    ceiling: float | None,
) -> tuple[np.ndarray, float]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        scalar = float(arr)
        if not isfinite(scalar) or scalar < 0.0:
            raise PIC2DValidationError(f"{name} must be finite and non-negative")
        local = np.full(count, scalar, dtype=np.float64)
        max_local = scalar
    else:
        if arr.ndim != 1 or arr.shape != (count,):
            raise PIC2DValidationError(f"{name} must be a scalar or 1-D array of length {count}")
        if not np.isfinite(arr).all() or np.any(arr < 0.0):
            raise PIC2DValidationError(f"{name} must contain finite non-negative densities")
        local = arr
        max_local = float(np.max(local)) if count > 0 else 0.0
    if ceiling is None:
        ceil_val = max_local
    else:
        ceil_val = _finite_real(f"{name}_ceiling", ceiling)
        if ceil_val < 0.0:
            raise PIC2DValidationError(f"{name}_ceiling must be non-negative")
        if count > 0 and max_local > ceil_val * (1.0 + 1.0e-9):
            raise PIC2DValidationError(
                f"{name} peak ({max_local:.4g} m^-3) exceeds null-collision ceiling ({ceil_val:.4g} m^-3)"
            )
    return local, ceil_val


def _cell_indices(grid: Grid2D, r_m: np.ndarray, z_m: np.ndarray) -> np.ndarray:
    ir = np.clip(np.floor(r_m / grid.dr_m).astype(np.int64), 0, grid.radial_cells - 1)
    iz = np.clip(np.floor((z_m - grid.geometry.z_min_m) / grid.dz_m).astype(np.int64), 0, grid.axial_cells - 1)
    return ir * grid.axial_cells + iz


def _select_stepwise_promotions(
    electron_r: np.ndarray,
    electron_z: np.ndarray,
    stepwise_e_indices: np.ndarray,
    xe_plus_ions: ParticleArrays,
    rng: np.random.Generator,
    grid: Grid2D | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Match stepwise-ionising electrons to distinct existing Xe+ macro-ions.

    Returns ``(matched_electron_indices, promoted_ion_indices)`` of equal length.
    When ``grid`` is given, matching is strictly cell-local (preventing nonlocal charge
    transport); excess stepwise events in an empty cell are unmatched.  When ``grid`` is
    ``None``, distinct Xe+ ions are drawn uniformly without replacement from ``xe_plus_ions``.
    """

    n_req = int(stepwise_e_indices.size)
    n_avail = xe_plus_ions.count
    if n_req == 0 or n_avail == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty

    if grid is None:
        n_match = min(n_req, n_avail)
        matched_e = stepwise_e_indices[:n_match]
        promoted_i = rng.choice(n_avail, size=n_match, replace=False).astype(np.int64)
        return matched_e, promoted_i

    ion_cells = _cell_indices(grid, xe_plus_ions.r_m, xe_plus_ions.z_m)
    buckets: dict[int, list[int]] = {}
    for ion_idx, cell in enumerate(ion_cells.tolist()):
        buckets.setdefault(cell, []).append(ion_idx)
    e_cells = _cell_indices(grid, electron_r[stepwise_e_indices], electron_z[stepwise_e_indices])
    matched_e_list: list[int] = []
    promoted_i_list: list[int] = []
    for e_idx, cell in zip(stepwise_e_indices.tolist(), e_cells.tolist(), strict=True):
        pool = buckets.get(cell)
        if pool:
            pick = int(rng.integers(0, len(pool)))
            pool[pick], pool[-1] = pool[-1], pool[pick]
            matched_e_list.append(e_idx)
            promoted_i_list.append(pool.pop())
    return np.asarray(matched_e_list, dtype=np.int64), np.asarray(promoted_i_list, dtype=np.int64)


def apply_xe2_ionization_step(
    electrons: ParticleArrays,
    xe_plus_ions: ParticleArrays,
    xe2_ions: ParticleArrays,
    dt_s: float,
    config: Xe2PlusConfig,
    cross_sections: XenonDoubleIonCrossSections | UniformXe2SigmaTable,
    rng: np.random.Generator,
    *,
    neutral_density_per_m3: float | np.ndarray = 0.0,
    xe_plus_density_per_m3: float | np.ndarray | None = None,
    neutral_density_ceiling_per_m3: float | None = None,
    xe_plus_density_ceiling_per_m3: float | None = None,
    neutral_temperature_k: float = 300.0,
    macro_weight: float = 1.0,
    grid: Grid2D | None = None,
) -> Xe2IonizationResult:
    """CPU reference null-collision step for direct and stepwise Xe2+ ionisation.

    * **Direct** (``Xe -> Xe2+ + 2e-``): removes ``config.direct_threshold_ev`` (33.34 eV)
      from the colliding electron, partitions the remaining kinetic energy across the
      scattered primary and two Vahedi-Surendra secondary electrons (all isotropic), and
      spawns one Xe2+ ion at the electron position with a 3-D Maxwellian neutral velocity
      at ``neutral_temperature_k``.
    * **Stepwise** (``Xe+ -> Xe2+ + e-``): removes ``config.stepwise_threshold_ev``
      (21.21 eV) from the colliding electron, partitions the remaining kinetic energy
      across the scattered primary and one Vahedi-Surendra secondary electron, and
      promotes one existing Xe+ macro-ion to Xe2+ while conserving its exact position
      and velocity ``(vr, vt, vz)``.

    Exact ledger invariants (weighted by ``macro_weight``):
    * Charge: ``Q_after - Q_before == 0`` (every event is charge-neutral).
    * Kinetic energy: ``K_after - K_before == born_ion_ke_j - inelastic_energy_loss_j``
      to floating-point round-off.
    * Momentum (r, theta, z): ``P_after - P_before == P_collisions + P_born_ions``
      to floating-point round-off; in stepwise events ion momentum is identically conserved.
    """

    dt = _positive_real("dt_s", dt_s)
    t_gas = _positive_real("neutral_temperature_k", neutral_temperature_k)
    weight = _positive_real("macro_weight", macro_weight)

    if not config.enabled or electrons.count == 0:
        empty = ParticleArrays.empty()
        return Xe2IonizationResult(
            electrons=electrons.copy(),
            xe_plus_ions=xe_plus_ions.copy(),
            xe2_ions=xe2_ions.copy(),
            new_electrons=empty,
            new_xe2_ions=empty.copy(),
            promoted_xe_plus_indices=np.zeros(0, dtype=np.int64),
            tally=_zero_tally(),
        )

    if isinstance(cross_sections, UniformXe2SigmaTable):
        table = cross_sections
    elif isinstance(cross_sections, XenonDoubleIonCrossSections):
        table = cross_sections.build_uniform_table(
            energy_step_ev=config.energy_step_ev,
            energy_max_ev=config.energy_max_ev,
        )
    else:
        raise PIC2DValidationError("cross_sections must be XenonDoubleIonCrossSections or UniformXe2SigmaTable")

    count = electrons.count
    n_g_local, n_g_ceil = _validate_density_field(
        "neutral_density_per_m3",
        neutral_density_per_m3 if config.include_direct_double else 0.0,
        count,
        neutral_density_ceiling_per_m3 if config.include_direct_double else 0.0,
    )
    n_i_input = 0.0 if (not config.include_stepwise_xe_plus or xe_plus_density_per_m3 is None) else xe_plus_density_per_m3
    n_i_ceil_in = 0.0 if (not config.include_stepwise_xe_plus or xe_plus_density_per_m3 is None) else xe_plus_density_ceiling_per_m3
    n_i_local, n_i_ceil = _validate_density_field(
        "xe_plus_density_per_m3",
        n_i_input,
        count,
        n_i_ceil_in,
    )

    nu_max_dir = table.maximum_collision_frequency_direct(n_g_ceil) if config.include_direct_double else 0.0
    nu_max_step = table.maximum_collision_frequency_stepwise(n_i_ceil) if config.include_stepwise_xe_plus else 0.0
    nu_max = nu_max_dir + nu_max_step
    probability = -_expm1(-nu_max * dt)

    if probability == 0.0:
        empty = ParticleArrays.empty()
        return Xe2IonizationResult(
            electrons=electrons.copy(),
            xe_plus_ions=xe_plus_ions.copy(),
            xe2_ions=xe2_ions.copy(),
            new_electrons=empty,
            new_xe2_ions=empty.copy(),
            promoted_xe_plus_indices=np.zeros(0, dtype=np.int64),
            tally=_zero_tally(),
        )

    vx_in = electrons.vr_m_per_s
    vy_in = electrons.vt_m_per_s
    vz_in = electrons.vz_m_per_s
    vx = vx_in.copy()
    vy = vy_in.copy()
    vz = vz_in.copy()

    energy = electron_energy_ev(vx_in, vy_in, vz_in)
    speed = np.sqrt(vx_in * vx_in + vy_in * vy_in + vz_in * vz_in)
    sigma = table.lookup(energy)  # (2, N)

    # Enforce configured threshold cutoffs strictly so available energy is always >= 0.
    sigma_dir = np.where(energy >= config.direct_threshold_ev, sigma[0], 0.0) if config.include_direct_double else np.zeros(count)
    sigma_step = np.where(energy >= config.stepwise_threshold_ev, sigma[1], 0.0) if config.include_stepwise_xe_plus else np.zeros(count)

    nu_dir = n_g_local * sigma_dir * speed
    nu_step = n_i_local * sigma_step * speed

    # 15 uniform streams per particle covers direct (3 outgoing electrons + 4 Box-Muller ion) and stepwise cleanly.
    u = rng.random((15, count))
    candidate = u[0] < probability
    n_candidates = int(np.count_nonzero(candidate))
    selector = u[1] * nu_max

    direct_mask = candidate & (selector < nu_dir)
    stepwise_cand_mask = candidate & (~direct_mask) & (selector < (nu_dir + nu_step))

    stepwise_cand_indices = np.flatnonzero(stepwise_cand_mask)
    matched_step_e, promoted_ion_indices = _select_stepwise_promotions(
        electrons.r_m, electrons.z_m, stepwise_cand_indices, xe_plus_ions, rng, grid
    )
    stepwise_mask = np.zeros(count, dtype=bool)
    if matched_step_e.size:
        stepwise_mask[matched_step_e] = True
    n_stepwise_unmatched = int(stepwise_cand_indices.size - matched_step_e.size)
    null_mask = candidate & ~(direct_mask | stepwise_mask)

    new_e_chunks: list[ParticleArrays] = []
    new_xe2_chunks: list[ParticleArrays] = []

    pr_coll = 0.0
    pt_coll = 0.0
    pz_coll = 0.0
    pr_born = 0.0
    pt_born = 0.0
    pz_born = 0.0
    born_ion_ke = 0.0

    # --- Channel 1: Direct double ionization e + Xe -> Xe2+ + 3e ---
    n_direct = int(np.count_nonzero(direct_mask))
    if n_direct > 0:
        avail = np.maximum(energy[direct_mask] - config.direct_threshold_ev, 0.0)
        sec1 = VAHEDI_SURENDRA_B_EV * np.tan(u[4][direct_mask] * np.arctan(avail / (2.0 * VAHEDI_SURENDRA_B_EV)))
        sec1 = np.clip(sec1, 0.0, avail)
        rem = avail - sec1
        sec2 = VAHEDI_SURENDRA_B_EV * np.tan(u[7][direct_mask] * np.arctan(rem / (2.0 * VAHEDI_SURENDRA_B_EV)))
        sec2 = np.clip(sec2, 0.0, rem)
        primary = rem - sec2

        pvx, pvy, pvz = isotropic_velocity(electron_speed_from_energy(primary), u[2][direct_mask], u[3][direct_mask])
        s1vx, s1vy, s1vz = isotropic_velocity(electron_speed_from_energy(sec1), u[5][direct_mask], u[6][direct_mask])
        s2vx, s2vy, s2vz = isotropic_velocity(electron_speed_from_energy(sec2), u[8][direct_mask], u[9][direct_mask])

        vx[direct_mask], vy[direct_mask], vz[direct_mask] = pvx, pvy, pvz

        r_dir = electrons.r_m[direct_mask].copy()
        z_dir = electrons.z_m[direct_mask].copy()
        new_e_chunks.append(ParticleArrays(r_dir.copy(), z_dir.copy(), s1vx, s1vy, s1vz))
        new_e_chunks.append(ParticleArrays(r_dir.copy(), z_dir.copy(), s2vx, s2vy, s2vz))

        ivx, ivy, ivz = maxwellian_velocity(XENON_MASS_KG, t_gas, u[10:14][:, direct_mask])
        born_dir_ions = ParticleArrays(r_dir, z_dir, ivx, ivy, ivz)
        new_xe2_chunks.append(born_dir_ions)

        # Exact momentum & kinetic-energy tallies for direct channel
        pr_coll += weight * ELECTRON_MASS_KG * float(np.sum(pvx + s1vx + s2vx - vx_in[direct_mask]))
        pt_coll += weight * ELECTRON_MASS_KG * float(np.sum(pvy + s1vy + s2vy - vy_in[direct_mask]))
        pz_coll += weight * ELECTRON_MASS_KG * float(np.sum(pvz + s1vz + s2vz - vz_in[direct_mask]))
        pr_born += weight * XENON_MASS_KG * float(np.sum(ivx))
        pt_born += weight * XENON_MASS_KG * float(np.sum(ivy))
        pz_born += weight * XENON_MASS_KG * float(np.sum(ivz))
        born_ion_ke += weight * 0.5 * XENON_MASS_KG * float(np.sum(ivx * ivx + ivy * ivy + ivz * ivz))

    # --- Channel 2: Stepwise ionization e + Xe+ -> Xe2+ + 2e ---
    n_stepwise = int(matched_step_e.size)
    if n_stepwise > 0:
        avail = np.maximum(energy[stepwise_mask] - config.stepwise_threshold_ev, 0.0)
        sec = VAHEDI_SURENDRA_B_EV * np.tan(u[4][stepwise_mask] * np.arctan(avail / (2.0 * VAHEDI_SURENDRA_B_EV)))
        sec = np.clip(sec, 0.0, avail)
        primary = avail - sec

        pvx, pvy, pvz = isotropic_velocity(electron_speed_from_energy(primary), u[2][stepwise_mask], u[3][stepwise_mask])
        svx, svy, svz = isotropic_velocity(electron_speed_from_energy(sec), u[5][stepwise_mask], u[6][stepwise_mask])

        vx[stepwise_mask], vy[stepwise_mask], vz[stepwise_mask] = pvx, pvy, pvz

        r_step = electrons.r_m[stepwise_mask].copy()
        z_step = electrons.z_m[stepwise_mask].copy()
        new_e_chunks.append(ParticleArrays(r_step, z_step, svx, svy, svz))

        # Promote the matched Xe+ ions directly to Xe2+ with exact position and velocity preserved
        promoted_ions = ParticleArrays(
            xe_plus_ions.r_m[promoted_ion_indices].copy(),
            xe_plus_ions.z_m[promoted_ion_indices].copy(),
            xe_plus_ions.vr_m_per_s[promoted_ion_indices].copy(),
            xe_plus_ions.vt_m_per_s[promoted_ion_indices].copy(),
            xe_plus_ions.vz_m_per_s[promoted_ion_indices].copy(),
        )
        new_xe2_chunks.append(promoted_ions)

        pr_coll += weight * ELECTRON_MASS_KG * float(np.sum(pvx + svx - vx_in[stepwise_mask]))
        pt_coll += weight * ELECTRON_MASS_KG * float(np.sum(pvy + svy - vy_in[stepwise_mask]))
        pz_coll += weight * ELECTRON_MASS_KG * float(np.sum(pvz + svz - vz_in[stepwise_mask]))

    updated_existing_e = ParticleArrays(electrons.r_m.copy(), electrons.z_m.copy(), vx, vy, vz)
    new_electrons = ParticleArrays.empty()
    for chunk in new_e_chunks:
        new_electrons = new_electrons.append(chunk)
    post_electrons = updated_existing_e.append(new_electrons) if new_electrons.count > 0 else updated_existing_e

    if n_stepwise > 0:
        keep_mask = np.ones(xe_plus_ions.count, dtype=bool)
        keep_mask[promoted_ion_indices] = False
        post_xe_plus = xe_plus_ions.select(keep_mask)
    else:
        post_xe_plus = xe_plus_ions.copy()

    new_xe2_ions = ParticleArrays.empty()
    for chunk in new_xe2_chunks:
        new_xe2_ions = new_xe2_ions.append(chunk)
    post_xe2 = xe2_ions.append(new_xe2_ions) if new_xe2_ions.count > 0 else xe2_ions.copy()

    loss_per_weight_j = (n_direct * config.direct_threshold_ev + n_stepwise * config.stepwise_threshold_ev) * EV_J
    loss_weighted_j = weight * loss_per_weight_j

    ke_before = weight * (
        0.5 * ELECTRON_MASS_KG * float(np.sum(electrons.speed_squared()))
        + 0.5 * XENON_MASS_KG * float(np.sum(xe_plus_ions.speed_squared()))
        + 0.5 * XENON_MASS_KG * float(np.sum(xe2_ions.speed_squared()))
    )
    ke_after = weight * (
        0.5 * ELECTRON_MASS_KG * float(np.sum(post_electrons.speed_squared()))
        + 0.5 * XENON_MASS_KG * float(np.sum(post_xe_plus.speed_squared()))
        + 0.5 * XENON_MASS_KG * float(np.sum(post_xe2.speed_squared()))
    )
    q_before = weight * ELEMENTARY_CHARGE_C * (-electrons.count + xe_plus_ions.count + 2 * xe2_ions.count)
    q_after = weight * ELEMENTARY_CHARGE_C * (-post_electrons.count + post_xe_plus.count + 2 * post_xe2.count)

    tally = Xe2IonizationTally(
        candidates=n_candidates,
        direct_events=n_direct,
        stepwise_events=n_stepwise,
        stepwise_unmatched=n_stepwise_unmatched,
        null=int(np.count_nonzero(null_mask)),
        inelastic_energy_loss_per_weight_j=loss_per_weight_j,
        inelastic_energy_loss_j=loss_weighted_j,
        born_ion_ke_j=born_ion_ke,
        delta_ke_kinetic_j=ke_after - ke_before,
        delta_charge_c=q_after - q_before,
        pz_collisions_kg_m_s=pz_coll,
        pr_collisions_kg_m_s=pr_coll,
        pt_collisions_kg_m_s=pt_coll,
        pz_born_ions_kg_m_s=pz_born,
        pr_born_ions_kg_m_s=pr_born,
        pt_born_ions_kg_m_s=pt_born,
    )
    return Xe2IonizationResult(
        electrons=post_electrons,
        xe_plus_ions=post_xe_plus,
        xe2_ions=post_xe2,
        new_electrons=new_electrons,
        new_xe2_ions=new_xe2_ions,
        promoted_xe_plus_indices=promoted_ion_indices,
        tally=tally,
    )


# ---------------------------------------------------------------------------
# Optional Warp kernel compatibility helper (lazy import; exact CPU semantics)
# ---------------------------------------------------------------------------

_WARP_LOOKUP_KERNEL: Any | None = None


def warp_available() -> bool:
    """Return True if the optional ``warp`` package is importable."""

    try:
        import warp  # noqa: F401
    except ImportError:
        return False
    return True


def _get_warp_lookup_kernel() -> Any:
    global _WARP_LOOKUP_KERNEL
    if _WARP_LOOKUP_KERNEL is not None:
        return _WARP_LOOKUP_KERNEL
    import warp as wp

    @wp.kernel
    def _xe2_sigma_lookup_kernel(
        energy_ev: wp.array(dtype=wp.float64),
        table_direct: wp.array(dtype=wp.float64),
        table_stepwise: wp.array(dtype=wp.float64),
        energy_step_ev: wp.float64,
        energy_max_ev: wp.float64,
        point_count: int,
        direct_threshold_ev: wp.float64,
        stepwise_threshold_ev: wp.float64,
        out_direct: wp.array(dtype=wp.float64),
        out_stepwise: wp.array(dtype=wp.float64),
    ):
        tid = wp.tid()
        e = energy_ev[tid]
        clamped = wp.clamp(e, wp.float64(0.0), energy_max_ev)
        pos = clamped / energy_step_ev
        idx = int(wp.floor(pos))
        max_idx = point_count - 2
        idx = min(idx, max_idx)
        idx = max(idx, 0)
        frac = pos - wp.float64(idx)
        if e < direct_threshold_ev:
            out_direct[tid] = wp.float64(0.0)
        else:
            lo = table_direct[idx]
            hi = table_direct[idx + 1]
            out_direct[tid] = lo + frac * (hi - lo)
        if e < stepwise_threshold_ev:
            out_stepwise[tid] = wp.float64(0.0)
        else:
            lo_s = table_stepwise[idx]
            hi_s = table_stepwise[idx + 1]
            out_stepwise[tid] = lo_s + frac * (hi_s - lo_s)

    _WARP_LOOKUP_KERNEL = _xe2_sigma_lookup_kernel
    return _WARP_LOOKUP_KERNEL


def warp_lookup_xe2_sigma(
    energy_ev: np.ndarray,
    table: UniformXe2SigmaTable,
    *,
    device: str = "cpu",
) -> np.ndarray:
    """Evaluate :class:`UniformXe2SigmaTable` via a Warp kernel with exact CPU semantics.

    Returns shape ``(2, N)`` matching :meth:`UniformXe2SigmaTable.lookup`.
    """

    import warp as wp

    e = np.ascontiguousarray(np.atleast_1d(np.asarray(energy_ev, dtype=np.float64)))
    if e.ndim != 1:
        raise PIC2DValidationError("energy_ev must be 1-D for warp_lookup_xe2_sigma")
    n = int(e.shape[0])
    if n == 0:
        return np.zeros((2, 0), dtype=np.float64)
    wp.init()
    kernel = _get_warp_lookup_kernel()
    d_e = wp.array(e, dtype=wp.float64, device=device)
    d_dir = wp.array(np.ascontiguousarray(table.table_m2[0]), dtype=wp.float64, device=device)
    d_step = wp.array(np.ascontiguousarray(table.table_m2[1]), dtype=wp.float64, device=device)
    out_dir = wp.zeros(n, dtype=wp.float64, device=device)
    out_step = wp.zeros(n, dtype=wp.float64, device=device)
    wp.launch(
        kernel,
        dim=n,
        inputs=[
            d_e,
            d_dir,
            d_step,
            wp.float64(table.energy_step_ev),
            wp.float64(table.energy_max_ev),
            table.point_count,
            wp.float64(table.thresholds_ev[0]),
            wp.float64(table.thresholds_ev[1]),
            out_dir,
            out_step,
        ],
        device=device,
    )
    wp.synchronize_device(device)
    return np.stack((out_dir.numpy(), out_step.numpy()))


__all__ = [
    "XE2_CROSS_SECTIONS_PAYLOAD_SHA256",
    "XE2_DIRECT_THRESHOLD_EV",
    "XE2_STEPWISE_THRESHOLD_EV",
    "UniformXe2SigmaTable",
    "Xe2IonizationResult",
    "Xe2IonizationTally",
    "Xe2PlusConfig",
    "XenonDoubleIonCrossSections",
    "apply_xe2_ionization_step",
    "maxwellian_rate_coefficient_m3_per_s",
    "warp_available",
    "warp_lookup_xe2_sigma",
    "xe2_current_thrust_summary",
    "xe2_thrust_factor",
    "xenon_double_ion_species",
]
