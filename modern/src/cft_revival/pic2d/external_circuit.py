"""Anode RLC PPU output filter and hollow-cathode keeper external circuit model.

Couples a Hall / CFT / HEMPT discharge power processing unit (PPU) output
filter and hollow-cathode keeper potential drop to the 2D axisymmetric PIC
Dirichlet anode boundary:

    L * d(i_supply)/dt = V_ps - R * i_supply - v_cap
    C * d(v_cap)/dt    = i_supply - I_d(t)

    v_cathode_drop     = V_k0 + R_k * I_d(t)   (clamped >= 0 if enabled)
    v_anode            = clamp(v_cap - v_cathode_drop, v_anode_min_v, v_anode_max_v)

All four circuit regimes are supported cleanly:
  * ``"rlc"`` (``L > 0, C > 0``): closed-form 2x2 implicit trapezoidal
    (Crank-Nicolson) integrator; unconditionally A-stable for any ``dt > 0``.
  * ``"rc"``  (``L == 0, C > 0``): implicit trapezoidal integrator when
    ``R > 0``; exact ideal voltage source ``v_cap = V_ps`` when ``R == 0``.
  * ``"rl"``  (``L > 0, C == 0``): instantaneous supply current
    ``i_supply = I_d`` with backward-Euler inductive drop ``L * dI_d/dt``.
  * ``"r"``   (``L == 0, C == 0``): exact algebraic resistive ballast
    ``i_supply = I_d``, ``v_cap = V_ps - R * I_d``.

When NVIDIA Warp is available, ``update_boundary_potential_device`` updates the
Dirichlet anode nodes in place on the device array so CUDA graph buffer
addresses remain stable across host sync intervals.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite, pi, sqrt
from numbers import Real
from typing import Any

import numpy as np

from .models import PIC2DDeviceError, PIC2DValidationError

try:
    import warp as wp
except (ImportError, RuntimeError):  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]


def _finite(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise PIC2DValidationError(f"{name} must be a real scalar, not {type(value).__name__}")
    converted = float(value)
    if not isfinite(converted):
        raise PIC2DValidationError(f"{name} must be finite")
    return converted


def _positive(name: str, value: object) -> float:
    converted = _finite(name, value)
    if converted <= 0.0:
        raise PIC2DValidationError(f"{name} must be positive")
    return converted


def _nonnegative(name: str, value: object) -> float:
    converted = _finite(name, value)
    if converted < 0.0:
        raise PIC2DValidationError(f"{name} must be non-negative")
    return converted


def _integer(name: str, value: object, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise PIC2DValidationError(f"{name} must be an integer")
    converted = int(value)
    if converted < minimum:
        raise PIC2DValidationError(f"{name} must be >= {minimum}")
    return converted


def _boolean(name: str, value: object) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise PIC2DValidationError(f"{name} must be a boolean, not {type(value).__name__}")
    return bool(value)


def _clamp(value: float, lower: float, upper: float) -> float:
    if value < lower:
        return lower
    if value > upper:
        return upper
    return value


@dataclass(frozen=True)
class ExternalCircuitConfig:
    """Configuration for the PPU anode RLC filter and cathode keeper drop."""

    enabled: bool = False
    supply_voltage_v: float = 300.0
    resistance_ohm: float = 10.0
    inductance_h: float = 1.0e-4
    capacitance_f: float = 1.0e-7
    cathode_keeper_drop_v: float = 0.0
    cathode_impedance_ohm: float = 0.0
    v_anode_min_v: float = 0.0
    v_anode_max_v: float = 2000.0
    clamp_cathode_drop: bool = True

    def __post_init__(self) -> None:
        enabled = _boolean("enabled", self.enabled)
        supply_voltage_v = _finite("supply_voltage_v", self.supply_voltage_v)
        resistance_ohm = _nonnegative("resistance_ohm", self.resistance_ohm)
        inductance_h = _nonnegative("inductance_h", self.inductance_h)
        capacitance_f = _nonnegative("capacitance_f", self.capacitance_f)
        cathode_keeper_drop_v = _nonnegative("cathode_keeper_drop_v", self.cathode_keeper_drop_v)
        cathode_impedance_ohm = _nonnegative("cathode_impedance_ohm", self.cathode_impedance_ohm)
        v_anode_min_v = _finite("v_anode_min_v", self.v_anode_min_v)
        v_anode_max_v = _finite("v_anode_max_v", self.v_anode_max_v)
        if v_anode_min_v > v_anode_max_v:
            raise PIC2DValidationError(
                f"v_anode_min_v ({v_anode_min_v}) must be <= v_anode_max_v ({v_anode_max_v})"
            )
        clamp_cathode_drop = _boolean("clamp_cathode_drop", self.clamp_cathode_drop)

        object.__setattr__(self, "enabled", enabled)
        object.__setattr__(self, "supply_voltage_v", supply_voltage_v)
        object.__setattr__(self, "resistance_ohm", resistance_ohm)
        object.__setattr__(self, "inductance_h", inductance_h)
        object.__setattr__(self, "capacitance_f", capacitance_f)
        object.__setattr__(self, "cathode_keeper_drop_v", cathode_keeper_drop_v)
        object.__setattr__(self, "cathode_impedance_ohm", cathode_impedance_ohm)
        object.__setattr__(self, "v_anode_min_v", v_anode_min_v)
        object.__setattr__(self, "v_anode_max_v", v_anode_max_v)
        object.__setattr__(self, "clamp_cathode_drop", clamp_cathode_drop)

    @property
    def regime(self) -> str:
        """Circuit topology regime: ``"rlc"``, ``"rc"``, ``"rl"``, or ``"r"``."""
        has_l = self.inductance_h > 0.0
        has_c = self.capacitance_f > 0.0
        if has_l and has_c:
            return "rlc"
        if has_c:
            return "rc"
        if has_l:
            return "rl"
        return "r"

    @property
    def lc_resonant_frequency_hz(self) -> float | None:
        """Undamped LC natural frequency ``1 / (2*pi*sqrt(L*C))`` in Hz, or ``None``."""
        if self.inductance_h > 0.0 and self.capacitance_f > 0.0:
            return 1.0 / (2.0 * pi * sqrt(self.inductance_h * self.capacitance_f))
        return None

    @property
    def damping_ratio(self) -> float | None:
        """Series-RL shunt-C damping ratio ``(R / 2) * sqrt(C / L)``, or ``None``."""
        if self.inductance_h > 0.0 and self.capacitance_f > 0.0:
            return 0.5 * self.resistance_ohm * sqrt(self.capacitance_f / self.inductance_h)
        return None

    @property
    def characteristic_impedance_ohm(self) -> float | None:
        """LC characteristic impedance ``sqrt(L / C)`` in ohms, or ``None``."""
        if self.inductance_h > 0.0 and self.capacitance_f > 0.0:
            return sqrt(self.inductance_h / self.capacitance_f)
        return None

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        return {
            "enabled": self.enabled,
            "supply_voltage_v": self.supply_voltage_v,
            "resistance_ohm": self.resistance_ohm,
            "inductance_h": self.inductance_h,
            "capacitance_f": self.capacitance_f,
            "cathode_keeper_drop_v": self.cathode_keeper_drop_v,
            "cathode_impedance_ohm": self.cathode_impedance_ohm,
            "v_anode_min_v": self.v_anode_min_v,
            "v_anode_max_v": self.v_anode_max_v,
            "clamp_cathode_drop": self.clamp_cathode_drop,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExternalCircuitConfig:
        """Deserialize configuration from a mapping, applying defaults for omitted keys."""
        if not isinstance(data, Mapping):
            raise PIC2DValidationError(
                f"ExternalCircuitConfig data must be a mapping, not {type(data).__name__}"
            )
        defaults = cls()
        allowed = set(defaults.to_dict().keys())
        unknown = set(data.keys()) - allowed
        if unknown:
            raise PIC2DValidationError(
                f"Unknown ExternalCircuitConfig field(s): {sorted(unknown)}"
            )
        return cls(
            enabled=data.get("enabled", defaults.enabled),
            supply_voltage_v=data.get("supply_voltage_v", defaults.supply_voltage_v),
            resistance_ohm=data.get("resistance_ohm", defaults.resistance_ohm),
            inductance_h=data.get("inductance_h", defaults.inductance_h),
            capacitance_f=data.get("capacitance_f", defaults.capacitance_f),
            cathode_keeper_drop_v=data.get(
                "cathode_keeper_drop_v", defaults.cathode_keeper_drop_v
            ),
            cathode_impedance_ohm=data.get(
                "cathode_impedance_ohm", defaults.cathode_impedance_ohm
            ),
            v_anode_min_v=data.get("v_anode_min_v", defaults.v_anode_min_v),
            v_anode_max_v=data.get("v_anode_max_v", defaults.v_anode_max_v),
            clamp_cathode_drop=data.get("clamp_cathode_drop", defaults.clamp_cathode_drop),
        )


@dataclass
class ExternalCircuitState:
    """Instantaneous dynamical state of the external PPU filter and cathode drop."""

    v_cap_v: float
    i_supply_a: float
    v_anode_v: float
    v_cathode_drop_v: float
    i_discharge_a: float
    time_s: float = 0.0
    steps: int = 0

    def __post_init__(self) -> None:
        self.v_cap_v = _finite("v_cap_v", self.v_cap_v)
        self.i_supply_a = _finite("i_supply_a", self.i_supply_a)
        self.v_anode_v = _finite("v_anode_v", self.v_anode_v)
        self.v_cathode_drop_v = _finite("v_cathode_drop_v", self.v_cathode_drop_v)
        self.i_discharge_a = _finite("i_discharge_a", self.i_discharge_a)
        self.time_s = _nonnegative("time_s", self.time_s)
        self.steps = _integer("steps", self.steps, minimum=0)

    def copy(self) -> ExternalCircuitState:
        """Return an independent copy of this state."""
        return ExternalCircuitState(
            v_cap_v=self.v_cap_v,
            i_supply_a=self.i_supply_a,
            v_anode_v=self.v_anode_v,
            v_cathode_drop_v=self.v_cathode_drop_v,
            i_discharge_a=self.i_discharge_a,
            time_s=self.time_s,
            steps=self.steps,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize state to a JSON-compatible dictionary."""
        return {
            "v_cap_v": self.v_cap_v,
            "i_supply_a": self.i_supply_a,
            "v_anode_v": self.v_anode_v,
            "v_cathode_drop_v": self.v_cathode_drop_v,
            "i_discharge_a": self.i_discharge_a,
            "time_s": self.time_s,
            "steps": self.steps,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExternalCircuitState:
        """Deserialize state from a mapping."""
        if not isinstance(data, Mapping):
            raise PIC2DValidationError(
                f"ExternalCircuitState data must be a mapping, not {type(data).__name__}"
            )
        required = {
            "v_cap_v",
            "i_supply_a",
            "v_anode_v",
            "v_cathode_drop_v",
            "i_discharge_a",
        }
        allowed = required | {"time_s", "steps"}
        missing = required - set(data.keys())
        if missing:
            raise PIC2DValidationError(
                f"Missing ExternalCircuitState field(s): {sorted(missing)}"
            )
        unknown = set(data.keys()) - allowed
        if unknown:
            raise PIC2DValidationError(
                f"Unknown ExternalCircuitState field(s): {sorted(unknown)}"
            )
        return cls(
            v_cap_v=data["v_cap_v"],
            i_supply_a=data["i_supply_a"],
            v_anode_v=data["v_anode_v"],
            v_cathode_drop_v=data["v_cathode_drop_v"],
            i_discharge_a=data["i_discharge_a"],
            time_s=data.get("time_s", 0.0),
            steps=data.get("steps", 0),
        )


def _compute_cathode_drop(config: ExternalCircuitConfig, i_discharge_a: float) -> float:
    drop = config.cathode_keeper_drop_v + config.cathode_impedance_ohm * i_discharge_a
    if config.clamp_cathode_drop and drop < 0.0:
        return 0.0
    return drop


class ExternalCircuitSolver:
    """Implicit trapezoidal solver for the PPU anode filter and cathode keeper drop."""

    def __init__(
        self,
        config: ExternalCircuitConfig,
        *,
        initial_state: ExternalCircuitState | None = None,
        initial_discharge_current_a: float = 0.0,
    ) -> None:
        if not isinstance(config, ExternalCircuitConfig):
            raise PIC2DValidationError(
                f"config must be an ExternalCircuitConfig, not {type(config).__name__}"
            )
        self._config = config
        if initial_state is not None:
            if not isinstance(initial_state, ExternalCircuitState):
                raise PIC2DValidationError(
                    "initial_state must be an ExternalCircuitState, "
                    f"not {type(initial_state).__name__}"
                )
            self._state = initial_state.copy()
        else:
            self._state = self.initial_steady_state(
                config, i_discharge_a=initial_discharge_current_a
            )

    @property
    def config(self) -> ExternalCircuitConfig:
        """Circuit configuration."""
        return self._config

    @property
    def state(self) -> ExternalCircuitState:
        """Snapshot copy of the current circuit state."""
        return self._state.copy()

    @classmethod
    def initial_steady_state(
        cls,
        config: ExternalCircuitConfig,
        i_discharge_a: float = 0.0,
    ) -> ExternalCircuitState:
        """Compute exact DC steady state for a constant discharge current ``i_discharge_a``."""
        if not isinstance(config, ExternalCircuitConfig):
            raise PIC2DValidationError(
                f"config must be an ExternalCircuitConfig, not {type(config).__name__}"
            )
        i_d = _finite("i_discharge_a", i_discharge_a)
        i_supply = i_d
        v_cap = config.supply_voltage_v - config.resistance_ohm * i_supply
        v_cathode_drop = _compute_cathode_drop(config, i_d)
        v_anode = _clamp(
            v_cap - v_cathode_drop,
            config.v_anode_min_v,
            config.v_anode_max_v,
        )
        return ExternalCircuitState(
            v_cap_v=v_cap,
            i_supply_a=i_supply,
            v_anode_v=v_anode,
            v_cathode_drop_v=v_cathode_drop,
            i_discharge_a=i_d,
            time_s=0.0,
            steps=0,
        )

    def step(
        self,
        dt_s: float,
        i_discharge_a: float,
        *,
        substeps: int = 1,
        i_discharge_prev: float | None = None,
    ) -> ExternalCircuitState:
        """Advance the circuit state by ``dt_s`` driven by discharge current ``i_discharge_a``.

        Parameters
        ----------
        dt_s:
            Positive time step in seconds.
        i_discharge_a:
            Thruster discharge current in amperes (positive from anode into plasma).
        substeps:
            Number of uniform sub-steps of size ``dt_s / substeps`` (default ``1``).
        i_discharge_prev:
            Optional discharge current at the start of the step. When supplied,
            the discharge current is linearly interpolated from
            ``i_discharge_prev`` to ``i_discharge_a`` across the step; when
            ``None`` (default), ``i_discharge_a`` is held constant over the step
            in RLC/RC regimes, and ``state.i_discharge_a`` provides the previous
            sample for ``dI_d/dt`` in the RL regime.
        """
        dt = _positive("dt_s", dt_s)
        i_curr = _finite("i_discharge_a", i_discharge_a)
        n_sub = _integer("substeps", substeps, minimum=1)
        i_prev_arg = (
            _finite("i_discharge_prev", i_discharge_prev)
            if i_discharge_prev is not None
            else None
        )

        cfg = self._config
        v_ps = cfg.supply_voltage_v
        r_ohm = cfg.resistance_ohm
        l_h = cfg.inductance_h
        c_f = cfg.capacitance_f
        regime = cfg.regime

        i_s = self._state.i_supply_a
        v_c = self._state.v_cap_v

        if regime == "rlc":
            h = dt / n_sub
            a = h / (2.0 * l_h)
            b = h / (2.0 * c_f)
            alpha = 1.0 + r_ohm * a
            one_minus_ra = 1.0 - r_ohm * a
            two_a_vps = 2.0 * a * v_ps
            det = alpha + a * b  # = (1 + R*h/(2L)) + h^2/(4*L*C) > 1
            inv_det = 1.0 / det

            for k in range(n_sub):
                if i_prev_arg is None:
                    i_d_mid = i_curr
                else:
                    frac = (k + 0.5) / n_sub
                    i_d_mid = i_prev_arg + frac * (i_curr - i_prev_arg)

                rhs_i = one_minus_ra * i_s - a * v_c + two_a_vps
                rhs_v = b * i_s + v_c - 2.0 * b * i_d_mid

                i_s_new = (rhs_i - a * rhs_v) * inv_det
                v_c_new = (b * rhs_i + alpha * rhs_v) * inv_det
                i_s = i_s_new
                v_c = v_c_new

        elif regime == "rc":
            if r_ohm > 0.0:
                h = dt / n_sub
                gamma = h / (2.0 * r_ohm * c_f)
                inv_one_plus_gamma = 1.0 / (1.0 + gamma)
                one_minus_gamma = 1.0 - gamma
                two_gamma = 2.0 * gamma

                for k in range(n_sub):
                    if i_prev_arg is None:
                        i_d_mid = i_curr
                    else:
                        frac = (k + 0.5) / n_sub
                        i_d_mid = i_prev_arg + frac * (i_curr - i_prev_arg)

                    v_c = (
                        one_minus_gamma * v_c + two_gamma * (v_ps - r_ohm * i_d_mid)
                    ) * inv_one_plus_gamma
                i_s = (v_ps - v_c) / r_ohm
            else:
                v_c = v_ps
                i_s = i_curr

        elif regime == "rl":
            i_prev_rl = i_prev_arg if i_prev_arg is not None else self._state.i_discharge_a
            di_dt = (i_curr - i_prev_rl) / dt
            i_s = i_curr
            v_c = v_ps - r_ohm * i_curr - l_h * di_dt

        else:  # regime == "r"
            i_s = i_curr
            v_c = v_ps - r_ohm * i_curr

        v_cathode_drop = _compute_cathode_drop(cfg, i_curr)
        v_anode = _clamp(
            v_c - v_cathode_drop,
            cfg.v_anode_min_v,
            cfg.v_anode_max_v,
        )

        self._state = ExternalCircuitState(
            v_cap_v=v_c,
            i_supply_a=i_s,
            v_anode_v=v_anode,
            v_cathode_drop_v=v_cathode_drop,
            i_discharge_a=i_curr,
            time_s=self._state.time_s + dt,
            steps=self._state.steps + 1,
        )
        return self._state.copy()

    def output_impedance(self, freq_hz: float) -> complex:
        """Analytical small-signal output impedance ``Z_out(j*omega)`` in ohms.

        Defined as ``-dV_anode / dI_d`` in the unclamped operating region:

            Z_out(j*omega) = (R + j*omega*L) / (1 - omega^2*L*C + j*omega*R*C) + R_k
        """
        f_hz = _nonnegative("freq_hz", freq_hz)
        omega = 2.0 * pi * f_hz
        cfg = self._config
        r_ohm = cfg.resistance_ohm
        l_h = cfg.inductance_h
        c_f = cfg.capacitance_f
        r_k = cfg.cathode_impedance_ohm

        num = complex(r_ohm, omega * l_h)
        den = complex(1.0 - omega * omega * l_h * c_f, omega * r_ohm * c_f)
        if den == 0.0j:
            return complex(float("inf"), 0.0)
        return num / den + r_k

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable telemetry and checkpointing summary."""
        cfg = self._config
        st = self._state
        unclamped_v_anode = st.v_cap_v - st.v_cathode_drop_v
        v_anode_clamped = (
            unclamped_v_anode < cfg.v_anode_min_v or unclamped_v_anode > cfg.v_anode_max_v
        )
        return {
            "enabled": cfg.enabled,
            "regime": cfg.regime,
            "lc_resonant_frequency_hz": cfg.lc_resonant_frequency_hz,
            "damping_ratio": cfg.damping_ratio,
            "characteristic_impedance_ohm": cfg.characteristic_impedance_ohm,
            "v_cap_v": st.v_cap_v,
            "i_supply_a": st.i_supply_a,
            "v_anode_v": st.v_anode_v,
            "v_cathode_drop_v": st.v_cathode_drop_v,
            "i_discharge_a": st.i_discharge_a,
            "v_anode_clamped": v_anode_clamped,
            "time_s": st.time_s,
            "steps": st.steps,
            "config": cfg.to_dict(),
            "state": st.to_dict(),
        }


if wp is not None:
    F64 = wp.float64

    @wp.kernel
    def update_anode_boundary_kernel(
        boundary: wp.array(dtype=F64),
        anode_mask: wp.array(dtype=wp.int32),
        v_anode: F64,
    ):
        n = wp.tid()
        if anode_mask[n] != 0:
            boundary[n] = v_anode


def update_boundary_potential_device(
    boundary: Any,
    anode_mask: Any,
    v_anode: float,
    device: Any,
) -> None:
    """Update Dirichlet anode nodes in place on a Warp device boundary array.

    Modifies ``boundary[n] = v_anode`` wherever ``anode_mask[n] != 0``, leaving
    all other nodes untouched and preserving device buffer addresses for CUDA
    graph stability.
    """
    if wp is None:
        raise PIC2DDeviceError("NVIDIA Warp is unavailable")
    v_anode_val = _finite("v_anode", v_anode)
    if not isinstance(boundary, wp.array) or not isinstance(anode_mask, wp.array):
        raise PIC2DValidationError("boundary and anode_mask must be warp.array instances")
    if boundary.ndim != 1 or anode_mask.ndim != 1:
        raise PIC2DValidationError("boundary and anode_mask must be 1D warp arrays")
    if boundary.shape != anode_mask.shape:
        raise PIC2DValidationError(
            f"boundary shape {boundary.shape} does not match anode_mask shape {anode_mask.shape}"
        )
    if boundary.dtype != wp.float64:
        raise PIC2DValidationError(f"boundary must have dtype float64, got {boundary.dtype}")
    if anode_mask.dtype != wp.int32:
        raise PIC2DValidationError(f"anode_mask must have dtype int32, got {anode_mask.dtype}")
    node_count = int(boundary.shape[0])
    if node_count == 0:
        return
    wp.launch(
        update_anode_boundary_kernel,
        dim=node_count,
        inputs=[boundary, anode_mask, F64(v_anode_val)],
        device=device,
    )
