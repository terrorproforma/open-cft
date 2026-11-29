"""Quasi-steady 0-D neutral inventory (model v1.3; v1.4 adds wall-ion recycling).

One scalar neutral density ``n_g(t)`` (uniform in space, as the static background it
replaces) obeys the atom balance of the channel volume ``V``::

    V dn_g/dt = Q_in + R(t) - S(t) - c n_g - (V / tau_g) (n_g - n_g*)

* ``Q_in`` is the prescribed feed [atoms/s];
* ``R`` (v1.4, ``wall_recycling``) is the wall-ion recycling source: every Xe+ absorbed
  at the dielectric wall or at the anode during the update interval returns to the
  inventory as a thermal neutral at the declared wall temperature, times the
  recombination coefficient (1.0: Szabo 2001 "recycled into the flow"; Brandt et al.
  2016 count ions "recycled after wall contact as neutrals").  Ions leaving through the
  exit plane are the beam and are not recycled.  v1.3 (``wall_recycling = False``) lost
  those atoms from the balance, which inflated the utilisation (literature review,
  blocker 3);
* ``S`` is the ionisation rate measured from the MCC tallies over the update interval;
* ``c n_g`` is thermal effusion through the exit plane, ``c = v_bar A_exit / 4``.  With
  recycling at a wall temperature different from the feed temperature the effusing
  population is a mixture; ``c`` uses the source-weighted mean thermal speed
  ``(Q_in v_bar(T_g) + R v_bar(T_w)) / (Q_in + R)`` of the current interval (exact for
  two non-interacting populations in steady state; an approximation during transients);
* the last term is an ARTIFICIAL relaxation toward the quasi-steady fixed point
  ``n_g* = (Q_in + R - S) / c`` with time constant ``tau_g``.  Without it
  (``relaxation_time_s = None``, the v1.4 default: the review found no precedent for the
  relaxation) the inventory relaxes on the physical effusion time ``V / c`` (~0.2 ms for
  the CFT channel), ~100x longer than a feasible run, so a plateau then needs >> 1 us.
  With it, the transient is not physical; only the fixed point (where the artificial
  term vanishes and ``Q_in + R = S + c n_g``) is.  When ``S > Q_in + R`` no fixed point
  exists (``n_g* < 0``): the relaxation is then SWITCHED OFF for the interval and the
  inventory follows the conservative balance alone (it decays at the physical rate,
  ``S - Q_in - R`` atoms per second, ~0.1 ms to empty the CFT channel at S = 1e17 /s).
  In the plume development run attempt 4 the GPU step graph had frozen the MCC density
  (a captured kernel scalar, fixed in warp_backend on 2026-09-04), so S ran past the feed
  unchecked by the falling n_g and the relaxation toward the then-negative fixed point
  emptied the channel in one 30 ns interval; with the self-consistent S(n_g) feedback the
  fixed point stays positive, and this guard only bounds the closure when the electron
  population grows faster than one interval.  ``artificial_relaxation_suspended`` in the
  advance record marks such intervals.

The linear ODE is integrated exactly over each update interval (``S`` and ``R`` held at
their measured interval means), and the five atom ledgers (fed, recycled, ionised,
effused, artificial) are the exact time integrals of the corresponding terms, so
``fed + recycled - ionised - effused - artificial = V (n_g,1 - n_g,0)`` to round-off.

The MCC null-collision ceiling stays at the initial density ``n_g0``; the real
collision frequency is scaled by ``n_g / n_g0``.  ``n_g > n_g0`` (which would break
the null-collision bound) and ``n_g < 0`` (inventory exhausted) fail closed.

Model v2.3.0 (``xe_collision_set_v2``): with Xe+ - Xe charge exchange on, a CEX event turns a
thermal atom of the inventory into the (slow) ion and the fast ion into a FAST NEUTRAL that is not a
particle.  The fast neutrals that leave the channel through the exit aperture (``ion_mcc`` decides
that by a straight-line flight through the cell mask) are the sixth ledger term ``fast_neutral_exit``
and the sink ``F`` of the balance ``V dn_g/dt = Q_in + R - S - F - c n_g``; fast neutrals that hit a
wall thermalise and never left, so they do not enter the balance.  The slow ion born from the atom
later either leaves as beam or is recycled at a wall like any other ion, so no atom is counted twice.
The ledger carries the key only when the sink is active (``fast_neutral_exit_rate_per_s`` given), so
v1.3 / v1.4 inventories and their checkpoints are byte-identical.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, expm1, isfinite, pi, radians, sin, sqrt
from numbers import Real
from typing import Any

import numpy as np

from .models import Grid2D, PIC2DStabilityError, PIC2DValidationError

BOLTZMANN_J_PER_K = 1.380649e-23
XENON_MASS_KG = 2.1801714e-25
NEUTRAL_LEDGER_KEYS = ("fed", "ionized", "effused", "artificial", "recycled")
_V13_LEDGER_KEYS = NEUTRAL_LEDGER_KEYS[:4]
# v2.3.0: the fast-neutral (CEX) exit sink; present in a state's ledger only when the ion MCC is configured
FAST_NEUTRAL_EXIT_KEY = "fast_neutral_exit"
NEUTRAL_LEDGER_KEYS_V2 = (*NEUTRAL_LEDGER_KEYS, FAST_NEUTRAL_EXIT_KEY)
# R6: plume neutraliser propellant source; present in a state's ledger only when neutralizer_gas is enabled
NEUTRALIZER_FED_KEY = "neutralizer_fed"
NEUTRAL_LEDGER_KEYS_V3 = (*NEUTRAL_LEDGER_KEYS_V2, NEUTRALIZER_FED_KEY)


def _finite_real(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise PIC2DValidationError(f"{name} must be a real scalar, not {type(value).__name__}")
    out = float(value)
    if not isfinite(out):
        raise PIC2DValidationError(f"{name} must be finite")
    return out


@dataclass(frozen=True, slots=True)
class NeutralizerGasConfig:
    """External cathode / neutraliser xenon plume source (R6 free-molecular cosine effusion).

    Models the neutraliser's own propellant flow (typically 10-20 % of the anode flow) as an
    additive free-molecular cosine-law effusion cone rooted at ``(orifice_r_m, orifice_z_m)``
    in the plume (``orifice_z_m >= z_exit``).  ``plume_axis_angle_deg`` gives the cone axis
    in the ``(r, z)`` plane measured from ``+z`` toward ``-r``:

    * ``0 deg``: purely axially downstream ``(u_r, u_z) = (0, +1)``;
    * ``90 deg``: purely radially inward toward the beam axis ``(u_r, u_z) = (-1, 0)``;
    * ``180 deg``: purely axially upstream ``(u_r, u_z) = (0, -1)``.

    The local density is softened with ``orifice_radius_m`` (``rho_eff^2 = rho^2 + r_0^2``)
    and capped cleanly at the orifice effusion density ``Q_neut / (pi r_0^2 v_bar / 4)``.
    """

    enabled: bool = False
    mass_flow_kg_per_s: float = 0.0
    orifice_r_m: float = 0.0
    orifice_z_m: float = 0.0
    temperature_k: float = 500.0
    orifice_radius_m: float = 0.001
    plume_axis_angle_deg: float = 90.0

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise PIC2DValidationError("neutralizer_gas.enabled must be a bool")
        mdot = _finite_real("mass_flow_kg_per_s", self.mass_flow_kg_per_s)
        if self.enabled:
            if mdot <= 0.0:
                raise PIC2DValidationError("neutralizer mass_flow_kg_per_s must be positive when enabled")
        elif mdot < 0.0:
            raise PIC2DValidationError("neutralizer mass_flow_kg_per_s must be non-negative")
        orifice_r = _finite_real("orifice_r_m", self.orifice_r_m)
        if orifice_r < 0.0:
            raise PIC2DValidationError("neutralizer orifice_r_m must be non-negative")
        orifice_z = _finite_real("orifice_z_m", self.orifice_z_m)
        temp = _finite_real("temperature_k", self.temperature_k)
        if temp <= 0.0:
            raise PIC2DValidationError("neutralizer temperature_k must be positive")
        radius = _finite_real("orifice_radius_m", self.orifice_radius_m)
        if radius <= 0.0:
            raise PIC2DValidationError("neutralizer orifice_radius_m must be positive")
        angle = _finite_real("plume_axis_angle_deg", self.plume_axis_angle_deg)
        if not -180.0 <= angle <= 180.0:
            raise PIC2DValidationError("neutralizer plume_axis_angle_deg must lie in [-180, 180]")
        object.__setattr__(self, "mass_flow_kg_per_s", mdot)
        object.__setattr__(self, "orifice_r_m", orifice_r)
        object.__setattr__(self, "orifice_z_m", orifice_z)
        object.__setattr__(self, "temperature_k", temp)
        object.__setattr__(self, "orifice_radius_m", radius)
        object.__setattr__(self, "plume_axis_angle_deg", angle)

    def validate_plume_location(self, z_exit_m: float) -> None:
        """Fail closed if an enabled neutraliser orifice lies upstream of the exit plane ``z_exit_m``."""

        z_exit = _finite_real("z_exit_m", z_exit_m)
        if self.enabled and self.orifice_z_m < z_exit:
            raise PIC2DValidationError(
                f"neutralizer orifice_z_m ({self.orifice_z_m:.6g} m) must lie in the plume region >= z_exit ({z_exit:.6g} m)"
            )

    def atoms_per_s(self, mass_kg: float = XENON_MASS_KG) -> float:
        """Neutraliser propellant flow in atoms/s (0 when disabled)."""

        m = _finite_real("mass_kg", mass_kg)
        if m <= 0.0:
            raise PIC2DValidationError("mass_kg must be positive")
        return 0.0 if not self.enabled else self.mass_flow_kg_per_s / m

    def orifice_density_per_m3(self, mass_kg: float = XENON_MASS_KG) -> float:
        """Orifice effusion cap density ``Q_neut / (pi r_0^2 v_bar / 4)`` [m^-3] (0 when disabled)."""

        if not self.enabled:
            return 0.0
        q_neut = self.atoms_per_s(mass_kg)
        v_bar = mean_thermal_speed_m_per_s(self.temperature_k, mass_kg)
        return q_neut / (0.25 * pi * self.orifice_radius_m**2 * v_bar)

    def cold_gas_thrust_n(self, mass_kg: float = XENON_MASS_KG) -> float:
        """Axial cold-gas thrust contribution ``dot_m_neut * v_bar * cos(axis_angle)`` [N]."""

        if not self.enabled:
            return 0.0
        v_bar = mean_thermal_speed_m_per_s(self.temperature_k, mass_kg)
        return self.mass_flow_kg_per_s * v_bar * cos(radians(self.plume_axis_angle_deg))

    def density_m3(
        self,
        r_m: np.ndarray | float,
        z_m: np.ndarray | float,
        *,
        z_exit_m: float | None = None,
        mass_kg: float = XENON_MASS_KG,
    ) -> np.ndarray:
        """Evaluate the additive plume neutral density [m^-3] at ``(r_m, z_m)``."""

        return neutralizer_density_m3(self, r_m, z_m, z_exit_m=z_exit_m, mass_kg=mass_kg)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "mass_flow_kg_per_s": self.mass_flow_kg_per_s,
            "orifice_r_m": self.orifice_r_m,
            "orifice_z_m": self.orifice_z_m,
            "temperature_k": self.temperature_k,
            "orifice_radius_m": self.orifice_radius_m,
            "plume_axis_angle_deg": self.plume_axis_angle_deg,
        }


@dataclass(frozen=True, slots=True)
class NeutralInventoryConfig:
    """Prescribed feed, optional artificial relaxation, optional wall-ion recycling (v1.4)."""

    feed_atoms_per_s: float
    relaxation_time_s: float | None
    wall_recycling: bool = False
    recombination_coefficient: float = 1.0
    wall_temperature_k: float | None = None
    # v2.0 (plume run 1 lesson): with recycling on, the seeded ions return as atoms before the
    # ionisation catches up, so the inventory transiently EXCEEDS the zero-ionisation density
    # Q/c. The null-collision ceiling (mcc.neutral_density_per_m3) must then carry headroom
    # above Q/c, and the inventory starts at this declared density (None = at the ceiling, the
    # v1.3/v1.4 behaviour and identity).
    initial_density_per_m3: float | None = None
    # R6: optional external neutraliser gas source in the plume; absent from to_dict() when None or disabled
    neutralizer_gas: NeutralizerGasConfig | None = None

    def __post_init__(self) -> None:
        if not isfinite(self.feed_atoms_per_s) or self.feed_atoms_per_s <= 0.0:
            raise PIC2DValidationError("neutral feed must be positive")
        if self.initial_density_per_m3 is not None and (not isfinite(self.initial_density_per_m3) or self.initial_density_per_m3 <= 0.0):
            raise PIC2DValidationError("initial_density_per_m3 must be positive or None (start at the null-collision ceiling)")
        if self.relaxation_time_s is not None and (not isfinite(self.relaxation_time_s) or self.relaxation_time_s <= 0.0):
            raise PIC2DValidationError("neutral relaxation time must be positive or None (physical effusion time scale)")
        if not isinstance(self.wall_recycling, bool):
            raise PIC2DValidationError("wall_recycling must be a bool")
        if not isfinite(self.recombination_coefficient) or not 0.0 <= self.recombination_coefficient <= 1.0:
            raise PIC2DValidationError("recombination_coefficient must be in [0, 1]")
        if self.wall_temperature_k is not None and (not isfinite(self.wall_temperature_k) or self.wall_temperature_k <= 0.0):
            raise PIC2DValidationError("wall_temperature_k must be positive")
        if not self.wall_recycling and self.wall_temperature_k is not None:
            raise PIC2DValidationError("wall_temperature_k is only meaningful with wall_recycling")
        if self.neutralizer_gas is not None and not isinstance(self.neutralizer_gas, NeutralizerGasConfig):
            raise PIC2DValidationError("neutralizer_gas must be a NeutralizerGasConfig or None")

    def to_dict(self) -> dict[str, Any]:
        # v1.3 identity preserved: the recycling keys appear only when recycling is on
        out: dict[str, Any] = {"feed_atoms_per_s": self.feed_atoms_per_s, "relaxation_time_s": self.relaxation_time_s}
        if self.wall_recycling:
            out |= {"wall_recycling": True, "recombination_coefficient": self.recombination_coefficient,
                    "wall_temperature_k": self.wall_temperature_k}
        if self.initial_density_per_m3 is not None:   # identity of ceiling-started configs preserved
            out["initial_density_per_m3"] = self.initial_density_per_m3
        if self.neutralizer_gas is not None and self.neutralizer_gas.enabled:
            out["neutralizer_gas"] = self.neutralizer_gas.to_dict()
        return out


@dataclass(slots=True)
class NeutralState:
    density_per_m3: float
    ledger: dict[str, float]

    @classmethod
    def initial(
        cls,
        density_per_m3: float,
        *,
        fast_neutral_sink: bool = False,
        neutralizer_gas: bool = False,
    ) -> "NeutralState":
        keys: tuple[str, ...] = NEUTRAL_LEDGER_KEYS_V2 if fast_neutral_sink else NEUTRAL_LEDGER_KEYS
        if neutralizer_gas:
            keys = (*keys, NEUTRALIZER_FED_KEY)
        return cls(float(density_per_m3), {key: 0.0 for key in keys})

    def copy(self) -> "NeutralState":
        return NeutralState(self.density_per_m3, dict(self.ledger))

    @property
    def ledger_keys(self) -> tuple[str, ...]:
        """v1.4 layout, v2.3.0 fast-neutral layout, or R6 neutraliser layout."""

        if NEUTRALIZER_FED_KEY in self.ledger:
            return NEUTRAL_LEDGER_KEYS_V3
        return NEUTRAL_LEDGER_KEYS_V2 if FAST_NEUTRAL_EXIT_KEY in self.ledger else NEUTRAL_LEDGER_KEYS

    def to_array(self) -> np.ndarray:
        return np.array([self.density_per_m3, *(self.ledger.get(key, 0.0) for key in self.ledger_keys)], dtype=np.float64)

    @classmethod
    def from_array(cls, values: np.ndarray) -> "NeutralState":
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise PIC2DValidationError("neutral state array has the wrong shape or is nonfinite")
        if values.shape == (1 + len(_V13_LEDGER_KEYS),):          # v1.3 checkpoint: no recycled ledger yet
            ledger = {key: float(v) for key, v in zip(_V13_LEDGER_KEYS, values[1:], strict=True)} | {"recycled": 0.0}
        elif values.shape == (1 + len(NEUTRAL_LEDGER_KEYS),):
            ledger = {key: float(v) for key, v in zip(NEUTRAL_LEDGER_KEYS, values[1:], strict=True)}
        elif values.shape == (1 + len(NEUTRAL_LEDGER_KEYS_V2),):   # v2.3.0 checkpoint: fast-neutral exit sink
            ledger = {key: float(v) for key, v in zip(NEUTRAL_LEDGER_KEYS_V2, values[1:], strict=True)}
        elif values.shape == (1 + len(NEUTRAL_LEDGER_KEYS_V3),):   # R6 checkpoint: neutraliser plume source
            ledger = {key: float(v) for key, v in zip(NEUTRAL_LEDGER_KEYS_V3, values[1:], strict=True)}
        else:
            raise PIC2DValidationError("neutral state array has the wrong shape or is nonfinite")
        return cls(float(values[0]), ledger)

    def to_dict(self) -> dict[str, Any]:
        return {"density_per_m3": self.density_per_m3, "ledger": dict(self.ledger)}


def mean_thermal_speed_m_per_s(temperature_k: float, mass_kg: float = XENON_MASS_KG) -> float:
    return sqrt(8.0 * BOLTZMANN_J_PER_K * temperature_k / (pi * mass_kg))


def effusion_coefficient_m3_per_s(exit_area_m2: float, temperature_k: float, mass_kg: float = XENON_MASS_KG) -> float:
    """``c = v_bar A / 4``: effusion rate is ``c n_g`` [atoms/s]."""

    return 0.25 * mean_thermal_speed_m_per_s(temperature_k, mass_kg) * exit_area_m2


def feed_for_density(density_per_m3: float, exit_area_m2: float, temperature_k: float, mass_kg: float = XENON_MASS_KG) -> float:
    """Feed that balances effusion at ``density_per_m3`` with zero ionisation."""

    return density_per_m3 * effusion_coefficient_m3_per_s(exit_area_m2, temperature_k, mass_kg)


def mass_flow_mg_per_s(atoms_per_s: float, mass_kg: float = XENON_MASS_KG) -> float:
    return atoms_per_s * mass_kg * 1.0e6


def neutralizer_density_m3(
    config: NeutralizerGasConfig | None,
    r_m: np.ndarray | float,
    z_m: np.ndarray | float,
    *,
    z_exit_m: float | None = None,
    mass_kg: float = XENON_MASS_KG,
) -> np.ndarray:
    """Additive free-molecular cosine-effusion neutral density [m^-3] from the neutraliser orifice.

    Returns an array of zeros when ``config is None`` or ``not config.enabled``.  When enabled:

    * validates ``config.orifice_z_m >= z_exit_m`` whenever ``z_exit_m`` is provided and sets
      density to zero inside the channel (``z < z_exit_m``);
    * evaluates free-molecular cosine effusion along the unit cone axis
      ``(u_r, u_z) = (-sin(angle), cos(angle))`` with softening radius ``orifice_radius_m``
      (``rho_eff^2 = rho^2 + r_0^2``);
    * caps the density cleanly at ``n_orifice = Q_neut / (pi r_0^2 v_bar / 4)``.
    """

    r = np.asarray(r_m, dtype=np.float64)
    z = np.asarray(z_m, dtype=np.float64)
    if not np.isfinite(r).all() or not np.isfinite(z).all():
        raise PIC2DValidationError("r_m and z_m must be finite")
    if np.any(r < 0.0):
        raise PIC2DValidationError("r_m must be non-negative")
    shape = np.broadcast(r, z).shape
    if config is None or not config.enabled:
        return np.zeros(shape, dtype=np.float64)
    if not isinstance(config, NeutralizerGasConfig):
        raise PIC2DValidationError("config must be a NeutralizerGasConfig or None")
    if z_exit_m is not None:
        config.validate_plume_location(z_exit_m)
    m = _finite_real("mass_kg", mass_kg)
    if m <= 0.0:
        raise PIC2DValidationError("mass_kg must be positive")
    q_neut = config.mass_flow_kg_per_s / m
    v_bar = mean_thermal_speed_m_per_s(config.temperature_k, m)
    n_orifice = q_neut / (0.25 * pi * config.orifice_radius_m**2 * v_bar)
    dr = r - config.orifice_r_m
    dz = z - config.orifice_z_m
    rho2 = dr * dr + dz * dz
    alpha = radians(config.plume_axis_angle_deg)
    axis_r = -sin(alpha)
    axis_z = cos(alpha)
    dot = dr * axis_r + dz * axis_z
    with np.errstate(invalid="ignore", divide="ignore"):
        cos_theta = np.where(rho2 > 0.0, dot / np.sqrt(rho2), 1.0)
    rho_eff2 = rho2 + config.orifice_radius_m**2
    # Free-molecular cosine effusion: flux Gamma = Q cos(theta) / (pi rho^2),
    # effusing mean speed v_eff = (3 pi / 8) v_bar -> n = 8 Q cos(theta) / (3 pi^2 v_bar rho_eff^2)
    n_cone = (8.0 * q_neut * np.maximum(cos_theta, 0.0)) / (3.0 * pi * pi * v_bar * rho_eff2)
    density = np.minimum(n_orifice, n_cone)
    if z_exit_m is not None:
        density = np.where(z >= float(z_exit_m), density, 0.0)
    return np.asarray(density, dtype=np.float64)


def plume_neutral_density_m3(
    geometry: Grid2D | Any,
    channel_density_per_m3: float,
    r_m: np.ndarray | float,
    z_m: np.ndarray | float,
    *,
    neutralizer_gas: NeutralizerGasConfig | None = None,
    mass_kg: float = XENON_MASS_KG,
) -> np.ndarray:
    """Two-zone channel/plume neutral density [m^-3], with optional additive neutraliser gas.

    When ``neutralizer_gas is None`` or ``not neutralizer_gas.enabled``, returns the exact
    v2.0 channel + anode-aperture cosine-effusion density with zero extra arithmetic (bitwise
    identical to legacy).  When enabled, adds :func:`neutralizer_density_m3` in the plume
    region (``z >= z_exit``).
    """

    n_channel = _finite_real("channel_density_per_m3", channel_density_per_m3)
    if n_channel < 0.0:
        raise PIC2DValidationError("channel_density_per_m3 must be non-negative")
    geom = geometry.geometry if isinstance(geometry, Grid2D) else geometry
    r = np.asarray(r_m, dtype=np.float64)
    z = np.asarray(z_m, dtype=np.float64)
    shape = np.ones(np.broadcast(r, z).shape, dtype=np.float64)
    if geom.has_plume:
        dz_exit = z - geom.z_max_m
        plume = dz_exit >= 0.0
        rho2 = r**2 + dz_exit**2
        with np.errstate(invalid="ignore", divide="ignore"):
            cos_theta = np.where(rho2 > 0.0, dz_exit / np.sqrt(rho2), 1.0)
            cone = 2.0 * pi * geom.exit_radius_m**2 * cos_theta / (3.0 * pi**2 * np.where(rho2 > 0.0, rho2, np.inf))
        shape = np.where(plume, np.minimum(0.5, np.maximum(cone, 0.0)), shape)
    base = n_channel * shape
    if neutralizer_gas is None or not neutralizer_gas.enabled:
        return base
    return base + neutralizer_density_m3(neutralizer_gas, r, z, z_exit_m=geom.z_max_m, mass_kg=mass_kg)


def cold_gas_thrust_n(
    effusion_rate_per_s: float,
    temperature_k: float,
    *,
    neutralizer_gas: NeutralizerGasConfig | None = None,
    mass_kg: float = XENON_MASS_KG,
) -> float:
    """Total cold-gas axial thrust [N]: anode aperture effusion plus optional neutraliser term.

    When ``neutralizer_gas is None`` or disabled, returns
    ``effusion_rate_per_s * mass_kg * (pi / 4) * v_bar(temperature_k)`` bitwise identically
    to the legacy formula.  When enabled, adds ``dot_m_neut * v_bar(T_neut) * cos(axis_angle)``.
    """

    effusion = _finite_real("effusion_rate_per_s", effusion_rate_per_s)
    if effusion < 0.0:
        raise PIC2DValidationError("effusion_rate_per_s must be non-negative")
    temp = _finite_real("temperature_k", temperature_k)
    if temp <= 0.0:
        raise PIC2DValidationError("temperature_k must be positive")
    m = _finite_real("mass_kg", mass_kg)
    if m <= 0.0:
        raise PIC2DValidationError("mass_kg must be positive")
    v_bar = mean_thermal_speed_m_per_s(temp, m)
    anode_cold_gas = effusion * m * (pi / 4.0) * v_bar
    if neutralizer_gas is None or not neutralizer_gas.enabled:
        return anode_cold_gas
    return anode_cold_gas + neutralizer_gas.cold_gas_thrust_n(m)


@dataclass(frozen=True, slots=True)
class NeutralAdvance:
    """One update: the new state plus the interval terms (all in atoms or atoms/s)."""

    state: NeutralState
    fixed_point_per_m3: float
    ionization_rate_per_s: float
    effusion_rate_per_s: float
    artificial_rate_per_s: float
    ledger_residual_atoms: float
    recycled_rate_per_s: float = 0.0
    effusion_coefficient_m3_per_s: float = 0.0
    artificial_relaxation_suspended: bool = False
    fast_neutral_exit_rate_per_s: float = 0.0     # v2.3.0 CEX sink (0 when the ion MCC is off)
    neutralizer_feed_rate_per_s: float = 0.0       # R6 neutraliser plume source (0 when off)
    neutralizer_cold_gas_thrust_n: float = 0.0     # R6 neutraliser axial cold-gas thrust (0 when off)


class NeutralInventory:
    """Exact integrator of the inventory ODE with the null-collision ceiling as a hard bound."""

    def __init__(
        self,
        config: NeutralInventoryConfig,
        *,
        ceiling_density_per_m3: float,
        exit_area_m2: float,
        temperature_k: float,
        volume_m3: float,
        mass_kg: float = XENON_MASS_KG,
        z_exit_m: float | None = None,
    ) -> None:
        if not isfinite(ceiling_density_per_m3) or ceiling_density_per_m3 <= 0.0:
            raise PIC2DValidationError("neutral ceiling density must be positive")
        if not isfinite(exit_area_m2) or exit_area_m2 <= 0.0 or not isfinite(volume_m3) or volume_m3 <= 0.0:
            raise PIC2DValidationError("exit area and channel volume must be positive")
        self.config = config
        self.ceiling = float(ceiling_density_per_m3)
        self.exit_area_m2 = float(exit_area_m2)
        self.temperature_k = float(temperature_k)
        self.volume_m3 = float(volume_m3)
        self.mass_kg = float(mass_kg)
        self.z_exit_m = None if z_exit_m is None else _finite_real("z_exit_m", z_exit_m)
        if config.neutralizer_gas is not None and config.neutralizer_gas.enabled:
            if self.z_exit_m is not None:
                config.neutralizer_gas.validate_plume_location(self.z_exit_m)
            self.neutralizer_gas: NeutralizerGasConfig | None = config.neutralizer_gas
        else:
            self.neutralizer_gas = None
        self.effusion_coefficient = effusion_coefficient_m3_per_s(exit_area_m2, temperature_k, mass_kg)
        self.wall_temperature_k = float(config.wall_temperature_k) if config.wall_temperature_k is not None else self.temperature_k
        self.wall_effusion_coefficient = effusion_coefficient_m3_per_s(exit_area_m2, self.wall_temperature_k, mass_kg)
        self.zero_ionization_density = config.feed_atoms_per_s / self.effusion_coefficient
        if self.zero_ionization_density > self.ceiling * (1.0 + 1e-12):
            raise PIC2DValidationError(
                "neutral feed exceeds the null-collision ceiling: zero-ionisation density "
                f"{self.zero_ionization_density:.4g} > n_g0 {self.ceiling:.4g} m^-3"
            )
        self.initial_density = self.ceiling if config.initial_density_per_m3 is None else float(config.initial_density_per_m3)
        if self.initial_density > self.ceiling * (1.0 + 1e-12):
            raise PIC2DValidationError(
                f"initial neutral density {self.initial_density:.4g} exceeds the null-collision ceiling {self.ceiling:.4g} m^-3"
            )

    @property
    def ceiling_headroom(self) -> float:
        """Ceiling over the zero-ionisation density Q/c (1.0 = no room for a recycling transient above Q/c)."""

        return self.ceiling / self.zero_ionization_density

    @property
    def physical_time_constant_s(self) -> float:
        return self.volume_m3 / self.effusion_coefficient

    @property
    def relaxation_on(self) -> bool:
        return self.config.relaxation_time_s is not None

    def effective_effusion_coefficient(self, recycled_rate_per_s: float = 0.0) -> float:
        """Source-weighted mixture effusion coefficient for the interval (equals ``c`` without recycling)."""

        q = self.config.feed_atoms_per_s
        if recycled_rate_per_s <= 0.0:
            return self.effusion_coefficient
        return (q * self.effusion_coefficient + recycled_rate_per_s * self.wall_effusion_coefficient) / (q + recycled_rate_per_s)

    def fixed_point(self, ionization_rate_per_s: float, recycled_rate_per_s: float = 0.0, fast_neutral_exit_rate_per_s: float = 0.0) -> float:
        """Quasi-steady density where feed + recycling = ionisation + fast-neutral exit + effusion (negative if the sinks exceed the sources)."""

        c = self.effective_effusion_coefficient(recycled_rate_per_s)
        return (self.config.feed_atoms_per_s + recycled_rate_per_s - ionization_rate_per_s - fast_neutral_exit_rate_per_s) / c

    def scale(self, state: NeutralState) -> float:
        return state.density_per_m3 / self.ceiling

    def neutralizer_density_m3(
        self,
        r_m: np.ndarray | float,
        z_m: np.ndarray | float,
        *,
        z_exit_m: float | None = None,
    ) -> np.ndarray:
        """Additive neutraliser plume density [m^-3] (zero array when disabled)."""

        exit_z = self.z_exit_m if z_exit_m is None else z_exit_m
        return neutralizer_density_m3(self.neutralizer_gas, r_m, z_m, z_exit_m=exit_z, mass_kg=self.mass_kg)

    def plume_neutral_density_m3(
        self,
        geometry: Grid2D | Any,
        state_or_density: NeutralState | float,
        r_m: np.ndarray | float,
        z_m: np.ndarray | float,
    ) -> np.ndarray:
        """Full channel + plume neutral density [m^-3], adding neutraliser gas when enabled."""

        n_channel = state_or_density.density_per_m3 if isinstance(state_or_density, NeutralState) else float(state_or_density)
        return plume_neutral_density_m3(
            geometry,
            n_channel,
            r_m,
            z_m,
            neutralizer_gas=self.neutralizer_gas,
            mass_kg=self.mass_kg,
        )

    def cold_gas_thrust_n(self, effusion_rate_per_s: float) -> float:
        """Total cold-gas axial thrust [N] (anode effusion + optional neutraliser projection)."""

        return cold_gas_thrust_n(
            effusion_rate_per_s,
            self.temperature_k,
            neutralizer_gas=self.neutralizer_gas,
            mass_kg=self.mass_kg,
        )

    def advance(
        self, state: NeutralState, ionization_rate_per_s: float, interval_s: float, recycled_ion_rate_per_s: float = 0.0,
        fast_neutral_exit_rate_per_s: float | None = None,
    ) -> NeutralAdvance:
        """Advance one interval; ``recycled_ion_rate_per_s`` is the wall+anode ion absorption rate (ignored unless recycling is on).

        ``fast_neutral_exit_rate_per_s`` (v2.3.0) is the rate at which CEX fast neutrals leave the channel through the exit
        aperture (atoms/s, from the ion MCC tallies); ``None`` (the default) keeps the v1.4 balance and ledger layout.
        """

        if not isfinite(ionization_rate_per_s) or ionization_rate_per_s < 0.0 or not isfinite(interval_s) or interval_s <= 0.0:
            raise PIC2DValidationError("ionisation rate must be finite and non-negative, interval positive")
        if not isfinite(recycled_ion_rate_per_s) or recycled_ion_rate_per_s < 0.0:
            raise PIC2DValidationError("recycled ion rate must be finite and non-negative")
        sink_on = fast_neutral_exit_rate_per_s is not None
        f = 0.0 if fast_neutral_exit_rate_per_s is None else float(fast_neutral_exit_rate_per_s)
        if not isfinite(f) or f < 0.0:
            raise PIC2DValidationError("fast-neutral exit rate must be finite and non-negative")
        q, s = self.config.feed_atoms_per_s, ionization_rate_per_s
        rec = self.config.recombination_coefficient * recycled_ion_rate_per_s if self.config.wall_recycling else 0.0
        c = self.effective_effusion_coefficient(rec)
        v, tau = self.volume_m3, self.config.relaxation_time_s
        n0 = state.density_per_m3
        n_star = (q + rec - s - f) / c if sink_on else (q + rec - s) / c
        # no fixed point when S (+ F) > Q + R: the artificial relaxation is suspended for this interval (conservative balance only)
        suspended = tau is not None and n_star < 0.0
        if suspended:
            tau = None
        # dn/dt = a - r n with a = (Q + R - S - F)/V + n*/tau  (= r n* when n* is the unclamped fixed point)
        r = c / v + (0.0 if tau is None else 1.0 / tau)
        a = ((q + rec - s - f) if sink_on else (q + rec - s)) / v + (0.0 if tau is None else n_star / tau)
        n_inf = a / r
        growth = -expm1(-r * interval_s)                # 1 - exp(-r dt), accurate for small r dt
        n1 = n_inf + (n0 - n_inf) * (1.0 - growth)
        integral_n = n_inf * interval_s + (n0 - n_inf) * growth / r   # int n dt over the interval
        fed = q * interval_s
        recycled = rec * interval_s
        ionized = s * interval_s
        effused = c * integral_n
        artificial = 0.0 if tau is None else (v / tau) * (integral_n - n_star * interval_s)
        if n1 < 0.0:
            raise PIC2DStabilityError(
                f"neutral inventory exhausted: n_g would reach {n1:.3g} m^-3 (S = {s:.3g} /s + fast-neutral exit {f:.3g} /s > "
                f"feed {q:.3g} + recycled {rec:.3g} /s)"
            )
        if n1 > self.ceiling * (1.0 + 1e-9):
            raise PIC2DStabilityError(f"neutral density {n1:.4g} exceeds the null-collision ceiling {self.ceiling:.4g} m^-3")
        ledger = {
            "fed": state.ledger["fed"] + fed,
            "ionized": state.ledger["ionized"] + ionized,
            "effused": state.ledger["effused"] + effused,
            "artificial": state.ledger["artificial"] + artificial,
            "recycled": state.ledger.get("recycled", 0.0) + recycled,
        }
        fast_exit = 0.0
        if sink_on:
            fast_exit = f * interval_s
            ledger[FAST_NEUTRAL_EXIT_KEY] = state.ledger.get(FAST_NEUTRAL_EXIT_KEY, 0.0) + fast_exit
        neut_rate = 0.0
        neut_thrust = 0.0
        if self.neutralizer_gas is not None:
            neut_rate = self.neutralizer_gas.atoms_per_s(self.mass_kg)
            neut_thrust = self.neutralizer_gas.cold_gas_thrust_n(self.mass_kg)
            ledger[NEUTRALIZER_FED_KEY] = state.ledger.get(NEUTRALIZER_FED_KEY, 0.0) + neut_rate * interval_s
        residual = (fed + recycled - ionized - effused - artificial - fast_exit) - v * (n1 - n0)
        return NeutralAdvance(
            NeutralState(n1, ledger), n_star, s, c * n1, 0.0 if tau is None else (v / tau) * (n1 - n_star),
            residual, rec, c, suspended, f, neut_rate, neut_thrust,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            **self.config.to_dict(),
            "ceiling_density_per_m3": self.ceiling,
            "exit_area_m2": self.exit_area_m2,
            "neutral_temperature_k": self.temperature_k,
            "channel_volume_m3": self.volume_m3,
            "mean_thermal_speed_m_per_s": mean_thermal_speed_m_per_s(self.temperature_k, self.mass_kg),
            "effusion_coefficient_m3_per_s": self.effusion_coefficient,
            "zero_ionization_density_per_m3": self.zero_ionization_density,
            "initial_density_per_m3": self.initial_density,
            "ceiling_headroom_over_zero_ionization": self.ceiling_headroom,
            "physical_time_constant_s": self.physical_time_constant_s,
            "mass_flow_mg_per_s": mass_flow_mg_per_s(self.config.feed_atoms_per_s, self.mass_kg),
            "wall_recycling": self.config.wall_recycling,
            "wall_temperature_k": self.wall_temperature_k if self.config.wall_recycling else None,
            "wall_thermal_speed_m_per_s": mean_thermal_speed_m_per_s(self.wall_temperature_k, self.mass_kg) if self.config.wall_recycling else None,
            "relaxation": (
                "artificial exponential relaxation toward n_g* = (Q_in + R - S)/c per series interval"
                if self.relaxation_on else "OFF: physical effusion time scale V/c only (no artificial term)"
            ),
            "update": "exact linear-ODE integration per series interval; ledgers (fed, recycled, ionised, effused, artificial) are exact interval integrals",
            "transient_is_artificial": self.relaxation_on,
        }
        if self.neutralizer_gas is not None:
            out["neutralizer_feed_atoms_per_s"] = self.neutralizer_gas.atoms_per_s(self.mass_kg)
            out["neutralizer_orifice_density_per_m3"] = self.neutralizer_gas.orifice_density_per_m3(self.mass_kg)
            out["neutralizer_cold_gas_thrust_n"] = self.neutralizer_gas.cold_gas_thrust_n(self.mass_kg)
        return out


__all__ = [
    "FAST_NEUTRAL_EXIT_KEY",
    "NEUTRALIZER_FED_KEY",
    "NEUTRAL_LEDGER_KEYS",
    "NEUTRAL_LEDGER_KEYS_V2",
    "NEUTRAL_LEDGER_KEYS_V3",
    "NeutralAdvance",
    "NeutralInventory",
    "NeutralInventoryConfig",
    "NeutralState",
    "NeutralizerGasConfig",
    "cold_gas_thrust_n",
    "effusion_coefficient_m3_per_s",
    "feed_for_density",
    "mass_flow_mg_per_s",
    "mean_thermal_speed_m_per_s",
    "neutralizer_density_m3",
    "plume_neutral_density_m3",
]
