"""Async device-resident synchronization & decoupled neutral substeps (Tier 1.3).

Decouples high-frequency device-resident neutral substeps (e.g., every 50 PIC
steps inside a CUDA step graph) from infrequent host readback, particle
compaction, and ledger synchronization (e.g., every 500-1000 PIC steps).

Key components
--------------
* :class:`AsyncSyncConfig`: Frozen, validated configuration with JSON-safe
  ``to_dict`` / ``from_dict`` round-trip serialization.
* :class:`SyncSchedulePlan` & :class:`SyncMacroChunk`: Deterministic chunk
  planner decomposing any ``[start_step, start_step + n_steps)`` window into
  graph-capturable macro-chunks where neutral updates run on-device every
  ``neutral_substep_steps`` without forcing host synchronization, while host
  syncs occur only every ``host_sync_steps``, at requested diagnostic
  boundaries, and at window completion.
* :class:`DeviceTelemetryRingBuffer` & :class:`CpuTelemetryRingBuffer`:
  Device-resident (Warp, CUDA-graph-capturable via
  ``record_telemetry_slot_kernel``) and pure-NumPy CPU ring buffers of
  per-substep scalar telemetry with single batched pinned-host drain
  (``drain_to_records``), wraparound tracking, and fail-closed overflow /
  stability checks.
* :class:`DecoupledNeutralSubstepScheduler`: Verification and execution helper
  proving exact bitwise equivalence of neutral density trajectories between
  device-resident decoupled neutral substeps every ``K`` steps inside an
  ``M = q * K`` macro-window vs syncing every ``K`` steps.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from math import ceil, isfinite
from numbers import Real
from typing import Any

import numpy as np

from .models import PIC2DDeviceError, PIC2DStabilityError, PIC2DValidationError

try:
    import warp as wp
except (ImportError, RuntimeError):  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Telemetry row layout (12 x float64 per ring slot = 96 bytes/slot)
# ---------------------------------------------------------------------------
TEL_STEP = 0
TEL_E_ALIVE = 1
TEL_I_ALIVE = 2
TEL_I_DISCHARGE = 3
TEL_V_ANODE = 4
TEL_I_WALL_E = 5
TEL_I_WALL_I = 6
TEL_OVERFLOW_FLAG = 7
TEL_INVALID_FLAG = 8
TEL_PEAK_DENSITY = 9
TEL_MAX_SPEED2 = 10
TEL_NEUTRAL_SUBSTEPS = 11
TELEMETRY_STRIDE = 12

TELEMETRY_FIELDS: tuple[str, ...] = (
    "step",
    "e_alive",
    "i_alive",
    "i_discharge_a",
    "v_anode_v",
    "i_wall_e_a",
    "i_wall_i_a",
    "overflow_flag",
    "invalid_flag",
    "peak_density_per_m3",
    "max_speed2_m2_per_s2",
    "neutral_substeps",
)

# Ring metadata array layout (3 x int64): [write_cursor, read_cursor, ring_overflow_count]
_META_WRITE_CURSOR = 0
_META_READ_CURSOR = 1
_META_RING_OVERFLOW = 2
_META_SIZE = 3


# ---------------------------------------------------------------------------
# Validation helpers (matching pic2d/models.py and pic2d/external_circuit.py)
# ---------------------------------------------------------------------------
def _boolean(name: str, value: object) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise PIC2DValidationError(f"{name} must be a boolean, not {type(value).__name__}")
    return bool(value)


def _integer(name: str, value: object, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise PIC2DValidationError(f"{name} must be an integer, not {type(value).__name__}")
    converted = int(value)
    if converted < minimum:
        raise PIC2DValidationError(f"{name} must be >= {minimum}, got {converted}")
    return converted


def _finite(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise PIC2DValidationError(f"{name} must be a real scalar, not {type(value).__name__}")
    converted = float(value)
    if not isfinite(converted):
        raise PIC2DValidationError(f"{name} must be finite, got {value!r}")
    return converted


def _nonnegative(name: str, value: object) -> float:
    converted = _finite(name, value)
    if converted < 0.0:
        raise PIC2DValidationError(f"{name} must be non-negative, got {converted}")
    return converted


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class AsyncSyncConfig:
    """Configuration for async device-resident host sync & decoupled neutral substeps.

    Parameters
    ----------
    enabled:
        Master opt-in flag.  When ``False``, callers fall back to legacy coupled
        synchronization without changing existing run identities.
    host_sync_steps:
        Decoupled host readback, ledger update, and particle compaction cadence
        in PIC steps (typical production range: 500-1000).
    neutral_substep_steps:
        Device-resident neutral update cadence in PIC steps executed inside the
        CUDA graph / macro-chunk without forcing a host sync (e.g., 50).
    ring_buffer_slots:
        Capacity (number of scalar telemetry records) of the device-resident
        telemetry ring buffer drained once per host sync.
    compact_on_sync_only:
        When ``True``, particle and neutral array compaction runs only at host
        sync boundaries (never mid-chunk), preserving fixed CUDA graph array
        addresses across the entire macro-chunk.
    fail_closed_overflow:
        When ``True``, any particle/neutral capacity overflow, Courant invalid
        step, or telemetry ring-buffer wraparound overflow detected during host
        drain raises fail-closed immediately.
    """

    enabled: bool = False
    host_sync_steps: int = 500
    neutral_substep_steps: int = 50
    ring_buffer_slots: int = 32
    compact_on_sync_only: bool = True
    fail_closed_overflow: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "enabled", _boolean("enabled", self.enabled))
        object.__setattr__(self, "host_sync_steps", _integer("host_sync_steps", self.host_sync_steps, 1))
        object.__setattr__(
            self,
            "neutral_substep_steps",
            _integer("neutral_substep_steps", self.neutral_substep_steps, 1),
        )
        object.__setattr__(
            self,
            "ring_buffer_slots",
            _integer("ring_buffer_slots", self.ring_buffer_slots, 1),
        )
        object.__setattr__(
            self,
            "compact_on_sync_only",
            _boolean("compact_on_sync_only", self.compact_on_sync_only),
        )
        object.__setattr__(
            self,
            "fail_closed_overflow",
            _boolean("fail_closed_overflow", self.fail_closed_overflow),
        )

    @property
    def is_divisible(self) -> bool:
        """True when ``host_sync_steps`` is an exact multiple of ``neutral_substep_steps``."""
        return self.host_sync_steps % self.neutral_substep_steps == 0

    @property
    def neutral_substeps_per_sync(self) -> int:
        """Maximum number of neutral substeps that can fall in one ``host_sync_steps`` window."""
        return ceil(self.host_sync_steps / self.neutral_substep_steps)

    @property
    def min_lossless_ring_slots(self) -> int:
        """Minimum ring slots needed to guarantee zero overwrite in any single macro-chunk.

        Includes every neutral substep in a ``host_sync_steps`` window plus one
        extra slot for a non-aligned chunk-end / diagnostic boundary snapshot.
        """
        extra = 0 if self.is_divisible else 1
        return max(1, self.neutral_substeps_per_sync + extra)

    @property
    def nominal_sync_reduction_ratio(self) -> float:
        """Ideal host-sync reduction factor vs syncing every neutral substep."""
        if not self.enabled:
            return 1.0
        return float(self.host_sync_steps) / float(self.neutral_substep_steps)

    def validate_lossless_ring_capacity(self) -> None:
        """Fail closed if ``ring_buffer_slots`` cannot hold a full sync window losslessly."""
        required = self.min_lossless_ring_slots
        if self.ring_buffer_slots < required:
            raise PIC2DValidationError(
                f"ring_buffer_slots ({self.ring_buffer_slots}) is too small for lossless "
                f"telemetry over host_sync_steps={self.host_sync_steps} with "
                f"neutral_substep_steps={self.neutral_substep_steps} (need >= {required})"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        return {
            "enabled": self.enabled,
            "host_sync_steps": self.host_sync_steps,
            "neutral_substep_steps": self.neutral_substep_steps,
            "ring_buffer_slots": self.ring_buffer_slots,
            "compact_on_sync_only": self.compact_on_sync_only,
            "fail_closed_overflow": self.fail_closed_overflow,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AsyncSyncConfig:
        """Deserialize from a mapping, applying defaults for omitted keys and rejecting unknown keys."""
        if not isinstance(data, Mapping):
            raise PIC2DValidationError(
                f"AsyncSyncConfig data must be a mapping, not {type(data).__name__}"
            )
        defaults = cls()
        allowed = set(defaults.to_dict().keys())
        unknown = set(data.keys()) - allowed
        if unknown:
            raise PIC2DValidationError(f"Unknown AsyncSyncConfig field(s): {sorted(unknown)}")
        return cls(
            enabled=data.get("enabled", defaults.enabled),
            host_sync_steps=data.get("host_sync_steps", defaults.host_sync_steps),
            neutral_substep_steps=data.get("neutral_substep_steps", defaults.neutral_substep_steps),
            ring_buffer_slots=data.get("ring_buffer_slots", defaults.ring_buffer_slots),
            compact_on_sync_only=data.get("compact_on_sync_only", defaults.compact_on_sync_only),
            fail_closed_overflow=data.get("fail_closed_overflow", defaults.fail_closed_overflow),
        )


# ---------------------------------------------------------------------------
# Deterministic Macro-Chunk Schedule Planner
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class SyncMacroChunk:
    """One graph-capturable on-device execution window ending in a single host sync.

    Steps in this chunk are global 0-based indices ``range(start_step, end_step)``,
    producing completed 1-based step numbers ``range(start_step + 1, end_step + 1)``.
    Every neutral substep inside the chunk runs strictly on-device with zero host
    synchronization; a single host sync, overflow check, telemetry drain, and
    (optionally) compaction run at ``end_step``.
    """

    chunk_index: int
    start_step: int
    end_step: int
    n_steps: int
    neutral_substep_steps: tuple[int, ...]
    local_neutral_indices: tuple[int, ...]
    telemetry_record_steps: tuple[int, ...]
    is_cadence_sync: bool
    is_diagnostic_sync: bool
    is_window_end: bool
    requires_host_sync: bool = True
    requires_compaction: bool = True
    requires_overflow_check: bool = True
    graph_capturable: bool = True

    @property
    def neutral_substep_count(self) -> int:
        return len(self.neutral_substep_steps)

    @property
    def telemetry_slot_count(self) -> int:
        return len(self.telemetry_record_steps)

    @property
    def sync_reasons(self) -> tuple[str, ...]:
        reasons: list[str] = []
        if self.is_cadence_sync:
            reasons.append("cadence")
        if self.is_diagnostic_sync:
            reasons.append("diagnostic")
        if self.is_window_end:
            reasons.append("window_end")
        return tuple(reasons)

    def substep_segments(self) -> tuple[tuple[int, int, bool], ...]:
        """Decompose the macro-chunk into contiguous ``(seg_start, seg_end, ends_with_neutral)`` slices.

        Each slice ends either on an on-device neutral substep (``ends_with_neutral=True``)
        or on the final trailing steps before the host sync (``ends_with_neutral=False``).
        """
        segments: list[tuple[int, int, bool]] = []
        cursor = self.start_step
        for neutral_at in self.neutral_substep_steps:
            segments.append((cursor, neutral_at, True))
            cursor = neutral_at
        if cursor < self.end_step:
            segments.append((cursor, self.end_step, False))
        return tuple(segments)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_index": self.chunk_index,
            "start_step": self.start_step,
            "end_step": self.end_step,
            "n_steps": self.n_steps,
            "neutral_substep_steps": list(self.neutral_substep_steps),
            "local_neutral_indices": list(self.local_neutral_indices),
            "telemetry_record_steps": list(self.telemetry_record_steps),
            "is_cadence_sync": self.is_cadence_sync,
            "is_diagnostic_sync": self.is_diagnostic_sync,
            "is_window_end": self.is_window_end,
            "requires_host_sync": self.requires_host_sync,
            "requires_compaction": self.requires_compaction,
            "requires_overflow_check": self.requires_overflow_check,
            "graph_capturable": self.graph_capturable,
            "sync_reasons": list(self.sync_reasons),
        }


@dataclass(frozen=True, slots=True)
class SyncSchedulePlan:
    """Deterministic schedule of graph-capturable macro-chunks over a simulation window."""

    start_step: int
    n_steps: int
    end_step: int
    host_sync_steps: int
    neutral_substep_steps: int
    diagnostic_steps: tuple[int, ...]
    chunks: tuple[SyncMacroChunk, ...]

    @classmethod
    def plan_window(
        cls,
        start_step: int,
        n_steps: int,
        host_sync_steps: int,
        neutral_substep_steps: int,
        diagnostic_steps: Iterable[int] | None = None,
        *,
        compact_on_sync_only: bool = True,
    ) -> SyncSchedulePlan:
        """Decompose ``[start_step, start_step + n_steps)`` into macro-chunks.

        Invariants guaranteed by construction:
        1. Contiguous exact coverage: chunks tile ``[start_step, end_step)`` with
           no gaps and no overlaps; ``sum(c.n_steps) == n_steps``.
        2. Bounded chunk length: every chunk satisfies ``1 <= c.n_steps <= host_sync_steps``,
           so pre-allocated seed tables and capacity projections sized for
           ``host_sync_steps`` never overflow.
        3. Exact neutral substep alignment: neutral updates fire on-device at
           every global completed step ``s`` in ``(start_step, end_step]`` with
           ``s % neutral_substep_steps == 0``, independent of chunk boundaries
           or non-divisible cadences.
        4. Exact diagnostic & cadence sync alignment: every multiple of
           ``host_sync_steps``, every requested diagnostic step in
           ``(start_step, end_step]``, and ``end_step`` itself terminates a
           macro-chunk with a single host sync and overflow check.
        """
        start = _integer("start_step", start_step, 0)
        count = _integer("n_steps", n_steps, 0)
        sync_cadence = _integer("host_sync_steps", host_sync_steps, 1)
        neutral_cadence = _integer("neutral_substep_steps", neutral_substep_steps, 1)
        compact_flag = _boolean("compact_on_sync_only", compact_on_sync_only)
        end = start + count

        diag_set: set[int] = set()
        if diagnostic_steps is not None:
            for idx, raw_step in enumerate(diagnostic_steps):
                step_val = _integer(f"diagnostic_steps[{idx}]", raw_step, 0)
                if start < step_val <= end:
                    diag_set.add(step_val)
        diag_sorted = tuple(sorted(diag_set))

        if count == 0:
            return cls(
                start_step=start,
                n_steps=0,
                end_step=end,
                host_sync_steps=sync_cadence,
                neutral_substep_steps=neutral_cadence,
                diagnostic_steps=diag_sorted,
                chunks=(),
            )

        # Cadence boundaries: global multiples of host_sync_steps inside (start, end]
        first_cadence = ((start // sync_cadence) + 1) * sync_cadence
        cadence_set = set(range(first_cadence, end + 1, sync_cadence))

        # All host sync boundaries in (start, end]
        boundary_set = cadence_set | diag_set | {end}
        boundaries = sorted(boundary_set)

        chunks: list[SyncMacroChunk] = []
        chunk_start = start
        for chunk_idx, chunk_end in enumerate(boundaries):
            # Global completed steps s in (chunk_start, chunk_end] with s % neutral_cadence == 0
            first_neutral = ((chunk_start // neutral_cadence) + 1) * neutral_cadence
            neutrals = tuple(range(first_neutral, chunk_end + 1, neutral_cadence))
            local_neutrals = tuple(s - chunk_start - 1 for s in neutrals)

            # Record telemetry at every neutral substep, plus at chunk_end if not already recorded
            if neutrals and neutrals[-1] == chunk_end:
                telemetry_steps = neutrals
            else:
                telemetry_steps = neutrals + (chunk_end,)

            chunks.append(
                SyncMacroChunk(
                    chunk_index=chunk_idx,
                    start_step=chunk_start,
                    end_step=chunk_end,
                    n_steps=chunk_end - chunk_start,
                    neutral_substep_steps=neutrals,
                    local_neutral_indices=local_neutrals,
                    telemetry_record_steps=telemetry_steps,
                    is_cadence_sync=(chunk_end in cadence_set),
                    is_diagnostic_sync=(chunk_end in diag_set),
                    is_window_end=(chunk_end == end),
                    requires_host_sync=True,
                    requires_compaction=compact_flag,
                    requires_overflow_check=True,
                    graph_capturable=True,
                )
            )
            chunk_start = chunk_end

        return cls(
            start_step=start,
            n_steps=count,
            end_step=end,
            host_sync_steps=sync_cadence,
            neutral_substep_steps=neutral_cadence,
            diagnostic_steps=diag_sorted,
            chunks=tuple(chunks),
        )

    @classmethod
    def from_config(
        cls,
        config: AsyncSyncConfig,
        start_step: int,
        n_steps: int,
        diagnostic_steps: Iterable[int] | None = None,
    ) -> SyncSchedulePlan:
        """Build a schedule plan from an :class:`AsyncSyncConfig`.

        When ``config.enabled`` is ``False``, the effective host sync cadence
        falls back to ``min(config.host_sync_steps, config.neutral_substep_steps)``
        (legacy coupled sync at every neutral substep).
        """
        if not isinstance(config, AsyncSyncConfig):
            raise PIC2DValidationError(f"config must be an AsyncSyncConfig, not {type(config).__name__}")
        effective_sync = (
            config.host_sync_steps
            if config.enabled
            else min(config.host_sync_steps, config.neutral_substep_steps)
        )
        return cls.plan_window(
            start_step=start_step,
            n_steps=n_steps,
            host_sync_steps=effective_sync,
            neutral_substep_steps=config.neutral_substep_steps,
            diagnostic_steps=diagnostic_steps,
            compact_on_sync_only=config.compact_on_sync_only,
        )

    @property
    def total_steps(self) -> int:
        return sum(chunk.n_steps for chunk in self.chunks)

    @property
    def host_sync_count(self) -> int:
        return len(self.chunks)

    @property
    def host_sync_steps_at(self) -> tuple[int, ...]:
        return tuple(chunk.end_step for chunk in self.chunks)

    @property
    def neutral_substep_count(self) -> int:
        return sum(chunk.neutral_substep_count for chunk in self.chunks)

    @property
    def all_neutral_substeps(self) -> tuple[int, ...]:
        return tuple(s for chunk in self.chunks for s in chunk.neutral_substep_steps)

    @property
    def baseline_sync_count(self) -> int:
        """Number of host syncs required under legacy sync-every-neutral-substep execution."""
        if self.n_steps == 0:
            return 0
        baseline_boundaries = set(self.all_neutral_substeps) | set(self.diagnostic_steps) | {self.end_step}
        return len(baseline_boundaries)

    @property
    def sync_reduction_ratio(self) -> float:
        """Ratio of baseline coupled host syncs to planned decoupled host syncs."""
        if self.host_sync_count == 0:
            return 1.0
        return float(self.baseline_sync_count) / float(self.host_sync_count)

    @property
    def max_chunk_steps(self) -> int:
        return max((chunk.n_steps for chunk in self.chunks), default=0)

    @property
    def max_telemetry_slots_per_chunk(self) -> int:
        return max((chunk.telemetry_slot_count for chunk in self.chunks), default=0)

    def verify_ring_buffer_capacity(self, ring_buffer_slots: int) -> None:
        """Fail closed if a ring buffer of ``ring_buffer_slots`` would overflow in any chunk."""
        slots = _integer("ring_buffer_slots", ring_buffer_slots, 1)
        needed = self.max_telemetry_slots_per_chunk
        if slots < needed:
            raise PIC2DValidationError(
                f"ring_buffer_slots ({slots}) < max_telemetry_slots_per_chunk ({needed})"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_step": self.start_step,
            "n_steps": self.n_steps,
            "end_step": self.end_step,
            "host_sync_steps": self.host_sync_steps,
            "neutral_substep_steps": self.neutral_substep_steps,
            "diagnostic_steps": list(self.diagnostic_steps),
            "total_steps": self.total_steps,
            "host_sync_count": self.host_sync_count,
            "neutral_substep_count": self.neutral_substep_count,
            "baseline_sync_count": self.baseline_sync_count,
            "sync_reduction_ratio": self.sync_reduction_ratio,
            "max_chunk_steps": self.max_chunk_steps,
            "max_telemetry_slots_per_chunk": self.max_telemetry_slots_per_chunk,
            "chunks": [chunk.to_dict() for chunk in self.chunks],
        }


# ---------------------------------------------------------------------------
# Scalar Telemetry Record
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class TelemetryRecord:
    """One per-substep scalar telemetry snapshot drained from the ring buffer."""

    step: int
    e_alive: int
    i_alive: int
    i_discharge_a: float
    v_anode_v: float
    i_wall_e_a: float
    i_wall_i_a: float
    overflow_flag: bool = False
    invalid_flag: bool = False
    peak_density_per_m3: float = 0.0
    max_speed2_m2_per_s2: float = 0.0
    neutral_substeps: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "step", _integer("step", self.step, 0))
        object.__setattr__(self, "e_alive", _integer("e_alive", self.e_alive, 0))
        object.__setattr__(self, "i_alive", _integer("i_alive", self.i_alive, 0))
        object.__setattr__(self, "i_discharge_a", _finite("i_discharge_a", self.i_discharge_a))
        object.__setattr__(self, "v_anode_v", _finite("v_anode_v", self.v_anode_v))
        object.__setattr__(self, "i_wall_e_a", _finite("i_wall_e_a", self.i_wall_e_a))
        object.__setattr__(self, "i_wall_i_a", _finite("i_wall_i_a", self.i_wall_i_a))
        object.__setattr__(self, "overflow_flag", _boolean("overflow_flag", self.overflow_flag))
        object.__setattr__(self, "invalid_flag", _boolean("invalid_flag", self.invalid_flag))
        object.__setattr__(
            self,
            "peak_density_per_m3",
            _nonnegative("peak_density_per_m3", self.peak_density_per_m3),
        )
        object.__setattr__(
            self,
            "max_speed2_m2_per_s2",
            _nonnegative("max_speed2_m2_per_s2", self.max_speed2_m2_per_s2),
        )
        object.__setattr__(
            self,
            "neutral_substeps",
            _integer("neutral_substeps", self.neutral_substeps, 0),
        )

    def to_row(self) -> np.ndarray:
        """Pack into a contiguous ``float64[TELEMETRY_STRIDE]`` ring-buffer row."""
        return np.array(
            [
                float(self.step),
                float(self.e_alive),
                float(self.i_alive),
                self.i_discharge_a,
                self.v_anode_v,
                self.i_wall_e_a,
                self.i_wall_i_a,
                1.0 if self.overflow_flag else 0.0,
                1.0 if self.invalid_flag else 0.0,
                self.peak_density_per_m3,
                self.max_speed2_m2_per_s2,
                float(self.neutral_substeps),
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_row(cls, row: np.ndarray) -> TelemetryRecord:
        """Unpack a ``float64[TELEMETRY_STRIDE]`` row into a validated :class:`TelemetryRecord`."""
        arr = np.asarray(row, dtype=np.float64)
        if arr.shape != (TELEMETRY_STRIDE,):
            raise PIC2DValidationError(
                f"telemetry row must have shape ({TELEMETRY_STRIDE},), got {arr.shape}"
            )
        if not np.isfinite(arr).all():
            raise PIC2DValidationError("telemetry row contains non-finite values")
        return cls(
            step=int(round(float(arr[TEL_STEP]))),
            e_alive=int(round(float(arr[TEL_E_ALIVE]))),
            i_alive=int(round(float(arr[TEL_I_ALIVE]))),
            i_discharge_a=float(arr[TEL_I_DISCHARGE]),
            v_anode_v=float(arr[TEL_V_ANODE]),
            i_wall_e_a=float(arr[TEL_I_WALL_E]),
            i_wall_i_a=float(arr[TEL_I_WALL_I]),
            overflow_flag=bool(arr[TEL_OVERFLOW_FLAG] != 0.0),
            invalid_flag=bool(arr[TEL_INVALID_FLAG] != 0.0),
            peak_density_per_m3=max(0.0, float(arr[TEL_PEAK_DENSITY])),
            max_speed2_m2_per_s2=max(0.0, float(arr[TEL_MAX_SPEED2])),
            neutral_substeps=int(round(float(arr[TEL_NEUTRAL_SUBSTEPS]))),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "e_alive": self.e_alive,
            "i_alive": self.i_alive,
            "i_discharge_a": self.i_discharge_a,
            "v_anode_v": self.v_anode_v,
            "i_wall_e_a": self.i_wall_e_a,
            "i_wall_i_a": self.i_wall_i_a,
            "overflow_flag": self.overflow_flag,
            "invalid_flag": self.invalid_flag,
            "peak_density_per_m3": self.peak_density_per_m3,
            "max_speed2_m2_per_s2": self.max_speed2_m2_per_s2,
            "neutral_substeps": self.neutral_substeps,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TelemetryRecord:
        if not isinstance(data, Mapping):
            raise PIC2DValidationError(
                f"TelemetryRecord data must be a mapping, not {type(data).__name__}"
            )
        return cls(
            step=data["step"],
            e_alive=data["e_alive"],
            i_alive=data["i_alive"],
            i_discharge_a=data["i_discharge_a"],
            v_anode_v=data["v_anode_v"],
            i_wall_e_a=data["i_wall_e_a"],
            i_wall_i_a=data["i_wall_i_a"],
            overflow_flag=data.get("overflow_flag", False),
            invalid_flag=data.get("invalid_flag", False),
            peak_density_per_m3=data.get("peak_density_per_m3", 0.0),
            max_speed2_m2_per_s2=data.get("max_speed2_m2_per_s2", 0.0),
            neutral_substeps=data.get("neutral_substeps", 0),
        )


# ---------------------------------------------------------------------------
# Warp GPU Kernels (100% CUDA-graph capturable, zero host sync)
# ---------------------------------------------------------------------------
if wp is not None:
    _F64 = wp.float64
    _I32 = wp.int32
    _I64 = wp.int64

    @wp.kernel
    def record_telemetry_slot_kernel(
        base_step: wp.array(dtype=_I64),
        step_counter: wp.array(dtype=_I32),
        slots: wp.array(dtype=_I32),
        stats: wp.array(dtype=_F64),
        v_anode_dev: wp.array(dtype=_F64),
        neutral_stats: wp.array(dtype=_F64),
        has_neutral_stats: int,
        idx_e_anode: int,
        idx_i_anode: int,
        idx_e_wall: int,
        idx_i_wall: int,
        idx_overflow: int,
        idx_invalid: int,
        idx_peak_density: int,
        idx_max_speed2: int,
        idx_neutral_substeps: int,
        idx_neutral_overflow: int,
        charge_per_macro: _F64,
        dt_s: _F64,
        prev_counters: wp.array(dtype=_F64),
        ring_buffer: wp.array(dtype=_F64),
        ring_meta: wp.array(dtype=_I64),
        ring_capacity: int,
    ):
        """Record one per-substep scalar telemetry snapshot into the device ring buffer.

        Designed for ``dim=1`` launch inside ``wp.ScopedCapture`` (CUDA graph):
        reads only fixed-address device arrays (``base_step``, ``step_counter``,
        ``slots``, ``stats``, ``v_anode_dev``, ``neutral_stats``,
        ``prev_counters``), computes exact delta currents over the sub-interval,
        merges particle + neutral overflow flags, and advances the monotonic
        ring write cursor while counting any unread-slot overwrites.
        """
        if wp.tid() != 0:
            return

        local_step = _I64(step_counter[0]) + _I64(1)
        global_step = base_step[0] + local_step

        prev_step = prev_counters[4]
        delta_steps = _F64(local_step) - prev_step
        if delta_steps < _F64(1.0):
            delta_steps = _F64(1.0)
        dt_sub = delta_steps * dt_s

        cur_e_anode = stats[idx_e_anode]
        cur_i_anode = stats[idx_i_anode]
        cur_e_wall = stats[idx_e_wall]
        cur_i_wall = stats[idx_i_wall]

        d_e_anode = cur_e_anode - prev_counters[0]
        d_i_anode = cur_i_anode - prev_counters[1]
        d_e_wall = cur_e_wall - prev_counters[2]
        d_i_wall = cur_i_wall - prev_counters[3]

        prev_counters[0] = cur_e_anode
        prev_counters[1] = cur_i_anode
        prev_counters[2] = cur_e_wall
        prev_counters[3] = cur_i_wall
        prev_counters[4] = _F64(local_step)

        i_discharge = (d_e_anode - d_i_anode) * charge_per_macro / dt_sub
        i_wall_e = d_e_wall * charge_per_macro / dt_sub
        i_wall_i = d_i_wall * charge_per_macro / dt_sub

        overflow_val = _F64(0.0)
        if stats[idx_overflow] != _F64(0.0):
            overflow_val = _F64(1.0)
        if has_neutral_stats != 0 and neutral_stats[idx_neutral_overflow] != _F64(0.0):
            overflow_val = _F64(1.0)

        invalid_val = _F64(0.0)
        if stats[idx_invalid] != _F64(0.0):
            invalid_val = _F64(1.0)

        n_substeps = _F64(0.0)
        if has_neutral_stats != 0:
            n_substeps = neutral_stats[idx_neutral_substeps]

        seq = ring_meta[0]
        read_seq = ring_meta[1]
        cap64 = _I64(ring_capacity)
        if seq - read_seq >= cap64:
            ring_meta[2] = ring_meta[2] + _I64(1)

        slot_idx = int(seq % cap64)
        base = slot_idx * 12
        ring_buffer[base + 0] = _F64(global_step)
        ring_buffer[base + 1] = _F64(slots[0])
        ring_buffer[base + 2] = _F64(slots[1])
        ring_buffer[base + 3] = i_discharge
        ring_buffer[base + 4] = v_anode_dev[0]
        ring_buffer[base + 5] = i_wall_e
        ring_buffer[base + 6] = i_wall_i
        ring_buffer[base + 7] = overflow_val
        ring_buffer[base + 8] = invalid_val
        ring_buffer[base + 9] = stats[idx_peak_density]
        ring_buffer[base + 10] = stats[idx_max_speed2]
        ring_buffer[base + 11] = n_substeps
        ring_meta[0] = seq + _I64(1)

    @wp.kernel
    def record_direct_telemetry_slot_kernel(
        row_in: wp.array(dtype=_F64),
        ring_buffer: wp.array(dtype=_F64),
        ring_meta: wp.array(dtype=_I64),
        ring_capacity: int,
    ):
        """Append a pre-packed 12-float64 telemetry row into the device ring buffer."""
        if wp.tid() != 0:
            return
        seq = ring_meta[0]
        read_seq = ring_meta[1]
        cap64 = _I64(ring_capacity)
        if seq - read_seq >= cap64:
            ring_meta[2] = ring_meta[2] + _I64(1)
        slot_idx = int(seq % cap64)
        base = slot_idx * 12
        for k in range(12):
            ring_buffer[base + k] = row_in[k]
        ring_meta[0] = seq + _I64(1)


# ---------------------------------------------------------------------------
# Pure-NumPy CPU Telemetry Ring Buffer (reference implementation & fallback)
# ---------------------------------------------------------------------------
class CpuTelemetryRingBuffer:
    """Pure-NumPy fixed-capacity telemetry ring buffer with wraparound & overflow checks.

    Matches :class:`DeviceTelemetryRingBuffer`'s API identically so host-side
    schedulers, CPU backend paths, and unit tests execute without requiring
    NVIDIA Warp or a GPU.
    """

    def __init__(
        self,
        capacity: int = 32,
        *,
        fail_closed_overflow: bool = True,
    ) -> None:
        self.capacity: int = _integer("capacity", capacity, 1)
        self.fail_closed_overflow: bool = _boolean("fail_closed_overflow", fail_closed_overflow)
        self._buffer: np.ndarray = np.zeros((self.capacity, TELEMETRY_STRIDE), dtype=np.float64)
        self._meta: np.ndarray = np.zeros(_META_SIZE, dtype=np.int64)
        self._base_step: int = 0
        self._prev_counters: np.ndarray = np.zeros(5, dtype=np.float64)
        self._total_drained: int = 0
        self._total_overflow_events: int = 0
        self._last_dropped_count: int = 0
        self.d2h_bytes: int = 0

    @property
    def write_cursor(self) -> int:
        return int(self._meta[_META_WRITE_CURSOR])

    @property
    def read_cursor(self) -> int:
        return int(self._meta[_META_READ_CURSOR])

    @property
    def unread_count(self) -> int:
        return int(self._meta[_META_WRITE_CURSOR] - self._meta[_META_READ_CURSOR])

    @property
    def retained_count(self) -> int:
        return min(self.unread_count, self.capacity)

    @property
    def dropped_count(self) -> int:
        return max(0, self.unread_count - self.capacity)

    @property
    def ring_overflow_count(self) -> int:
        return int(self._meta[_META_RING_OVERFLOW])

    @property
    def total_written(self) -> int:
        return self.write_cursor

    @property
    def total_drained(self) -> int:
        return self._total_drained

    @property
    def total_overflow_events(self) -> int:
        return self._total_overflow_events

    @property
    def last_dropped_count(self) -> int:
        return self._last_dropped_count

    def reset(self) -> None:
        """Clear all buffered telemetry, cursors, and overflow counters."""
        self._buffer.fill(0.0)
        self._meta.fill(0)
        self._base_step = 0
        self._prev_counters.fill(0.0)
        self._total_drained = 0
        self._total_overflow_events = 0
        self._last_dropped_count = 0

    def reset_interval(self, base_step: int = 0) -> None:
        """Start a new host-sync interval without discarding unread ring entries."""
        self._base_step = _integer("base_step", base_step, 0)
        self._prev_counters.fill(0.0)

    def record(self, record: TelemetryRecord) -> None:
        """Append one :class:`TelemetryRecord` into the ring buffer."""
        if not isinstance(record, TelemetryRecord):
            raise PIC2DValidationError(f"record must be a TelemetryRecord, not {type(record).__name__}")
        self._append_row(record.to_row())

    def record_values(
        self,
        *,
        step: int,
        e_alive: int,
        i_alive: int,
        i_discharge_a: float,
        v_anode_v: float,
        i_wall_e_a: float,
        i_wall_i_a: float,
        overflow_flag: bool = False,
        invalid_flag: bool = False,
        peak_density_per_m3: float = 0.0,
        max_speed2_m2_per_s2: float = 0.0,
        neutral_substeps: int = 0,
    ) -> None:
        """Construct and append a :class:`TelemetryRecord` directly from scalar values."""
        self.record(
            TelemetryRecord(
                step=step,
                e_alive=e_alive,
                i_alive=i_alive,
                i_discharge_a=i_discharge_a,
                v_anode_v=v_anode_v,
                i_wall_e_a=i_wall_e_a,
                i_wall_i_a=i_wall_i_a,
                overflow_flag=overflow_flag,
                invalid_flag=invalid_flag,
                peak_density_per_m3=peak_density_per_m3,
                max_speed2_m2_per_s2=max_speed2_m2_per_s2,
                neutral_substeps=neutral_substeps,
            )
        )

    def record_from_interval_stats(
        self,
        *,
        local_step: int,
        e_alive: int,
        i_alive: int,
        cum_e_anode: float,
        cum_i_anode: float,
        cum_e_wall: float,
        cum_i_wall: float,
        v_anode_v: float,
        charge_per_macro: float,
        dt_s: float,
        overflow_flag: bool = False,
        invalid_flag: bool = False,
        peak_density_per_m3: float = 0.0,
        max_speed2_m2_per_s2: float = 0.0,
        neutral_substeps: int = 0,
    ) -> None:
        """CPU mirror of ``record_telemetry_slot_kernel`` computing per-substep deltas."""
        loc = _integer("local_step", local_step, 1)
        prev_step = float(self._prev_counters[4])
        delta_steps = max(1.0, float(loc) - prev_step)
        dt_sub = delta_steps * _finite("dt_s", dt_s)
        if dt_sub <= 0.0:
            raise PIC2DValidationError("dt_s must be positive")
        q_macro = _finite("charge_per_macro", charge_per_macro)

        d_e_anode = float(cum_e_anode) - float(self._prev_counters[0])
        d_i_anode = float(cum_i_anode) - float(self._prev_counters[1])
        d_e_wall = float(cum_e_wall) - float(self._prev_counters[2])
        d_i_wall = float(cum_i_wall) - float(self._prev_counters[3])

        self._prev_counters[0] = float(cum_e_anode)
        self._prev_counters[1] = float(cum_i_anode)
        self._prev_counters[2] = float(cum_e_wall)
        self._prev_counters[3] = float(cum_i_wall)
        self._prev_counters[4] = float(loc)

        self.record_values(
            step=self._base_step + loc,
            e_alive=e_alive,
            i_alive=i_alive,
            i_discharge_a=(d_e_anode - d_i_anode) * q_macro / dt_sub,
            v_anode_v=v_anode_v,
            i_wall_e_a=d_e_wall * q_macro / dt_sub,
            i_wall_i_a=d_i_wall * q_macro / dt_sub,
            overflow_flag=overflow_flag,
            invalid_flag=invalid_flag,
            peak_density_per_m3=peak_density_per_m3,
            max_speed2_m2_per_s2=max_speed2_m2_per_s2,
            neutral_substeps=neutral_substeps,
        )

    def _append_row(self, row: np.ndarray) -> None:
        seq = int(self._meta[_META_WRITE_CURSOR])
        read_seq = int(self._meta[_META_READ_CURSOR])
        if seq - read_seq >= self.capacity:
            self._meta[_META_RING_OVERFLOW] += 1
        slot_idx = seq % self.capacity
        self._buffer[slot_idx, :] = row
        self._meta[_META_WRITE_CURSOR] = seq + 1

    def drain_to_records(self, *, fail_closed: bool | None = None) -> list[TelemetryRecord]:
        """Drain all unread telemetry records in exact chronological order.

        If ``fail_closed`` (defaulting to ``self.fail_closed_overflow``) is
        ``True``, raises:
        * :class:`PIC2DValidationError` on ring-buffer wraparound overflow or
          any particle/neutral capacity overflow flag in the drained records.
        * :class:`PIC2DStabilityError` on any Courant/invalid-step flag in the
          drained records.
        """
        enforce = self.fail_closed_overflow if fail_closed is None else _boolean("fail_closed", fail_closed)
        write_seq = int(self._meta[_META_WRITE_CURSOR])
        read_seq = int(self._meta[_META_READ_CURSOR])
        ring_ovf = int(self._meta[_META_RING_OVERFLOW])

        records, dropped, has_part_ovf, has_invalid = _extract_ring_records(
            self._buffer,
            capacity=self.capacity,
            write_seq=write_seq,
            read_seq=read_seq,
            ring_overflow_count=ring_ovf,
        )

        # Advance read cursor and clear ring overflow counter
        self._meta[_META_READ_CURSOR] = write_seq
        self._meta[_META_RING_OVERFLOW] = 0
        self._total_drained += len(records)
        self._last_dropped_count = dropped
        if dropped > 0 or ring_ovf > 0:
            self._total_overflow_events += max(dropped, ring_ovf)

        _enforce_drain_checks(
            records=records,
            dropped=dropped,
            ring_ovf=ring_ovf,
            has_part_ovf=has_part_ovf,
            has_invalid=has_invalid,
            capacity=self.capacity,
            enforce=enforce,
        )
        return records


# ---------------------------------------------------------------------------
# Warp GPU-Resident Telemetry Ring Buffer (with Pinned Batched Host Drain)
# ---------------------------------------------------------------------------
class DeviceTelemetryRingBuffer:
    """Warp GPU-resident telemetry ring buffer with pinned-memory batched drain.

    Designed for direct use inside ``WarpBackend``'s CUDA step graphs:
    * All writes go through :func:`record_telemetry_slot_kernel` (``dim=1``,
      fixed device addresses, zero host sync).
    * :meth:`drain_to_records` executes a single asynchronous D2H copy into
      pinned host memory followed by one device synchronization per
      ``host_sync_steps``.
    * Exposes the same high-level API as :class:`CpuTelemetryRingBuffer`.
    """

    def __init__(
        self,
        capacity: int = 32,
        *,
        device: Any = "cuda:0",
        fail_closed_overflow: bool = True,
    ) -> None:
        if wp is None:
            raise PIC2DDeviceError("NVIDIA Warp is unavailable; use CpuTelemetryRingBuffer on CPU-only hosts")
        self.capacity: int = _integer("capacity", capacity, 1)
        self.fail_closed_overflow: bool = _boolean("fail_closed_overflow", fail_closed_overflow)
        wp.init()
        self.device = wp.get_device(device)
        dev = self.device
        pinned = bool(dev.is_cuda)

        # Device-resident buffers (fixed addresses for CUDA graph capture)
        self._dev_buffer = wp.zeros(self.capacity * TELEMETRY_STRIDE, dtype=wp.float64, device=dev)
        self._dev_meta = wp.zeros(_META_SIZE, dtype=wp.int64, device=dev)
        self._dev_base_step = wp.zeros(1, dtype=wp.int64, device=dev)
        self._dev_prev_counters = wp.zeros(5, dtype=wp.float64, device=dev)
        self._dev_row_staging = wp.zeros(TELEMETRY_STRIDE, dtype=wp.float64, device=dev)
        self._dev_dummy_neutral_stats = wp.zeros(1, dtype=wp.float64, device=dev)

        # Pinned host staging buffers for single batched D2H readback
        self._host_buffer = wp.zeros(self.capacity * TELEMETRY_STRIDE, dtype=wp.float64, device="cpu", pinned=pinned)
        self._host_meta = wp.zeros(_META_SIZE, dtype=wp.int64, device="cpu", pinned=pinned)
        self._host_meta_ack = wp.zeros(2, dtype=wp.int64, device="cpu", pinned=pinned)
        self._host_base_step = wp.zeros(1, dtype=wp.int64, device="cpu", pinned=pinned)
        self._host_row_staging = wp.zeros(TELEMETRY_STRIDE, dtype=wp.float64, device="cpu", pinned=pinned)

        # Host-side bookkeeping (never triggers unrequested device reads)
        self._total_drained: int = 0
        self._total_overflow_events: int = 0
        self._last_dropped_count: int = 0
        self._cached_write_cursor: int = 0
        self._cached_read_cursor: int = 0
        self.d2h_bytes: int = 0

    @property
    def total_drained(self) -> int:
        return self._total_drained

    @property
    def total_overflow_events(self) -> int:
        return self._total_overflow_events

    @property
    def last_dropped_count(self) -> int:
        return self._last_dropped_count

    @property
    def write_cursor(self) -> int:
        """Last observed write cursor (updated on ``drain_to_records`` / ``record`` / ``reset``)."""
        return self._cached_write_cursor

    @property
    def read_cursor(self) -> int:
        return self._cached_read_cursor

    def reset(self) -> None:
        """Zero all device ring buffers, cursors, and host counters."""
        self._dev_buffer.zero_()
        self._dev_meta.zero_()
        self._dev_base_step.zero_()
        self._dev_prev_counters.zero_()
        self._total_drained = 0
        self._total_overflow_events = 0
        self._last_dropped_count = 0
        self._cached_write_cursor = 0
        self._cached_read_cursor = 0

    def reset_interval(self, base_step: int = 0) -> None:
        """Prepare device delta counters and ``base_step`` at the start of a host-sync interval.

        Safe to call from ``WarpBackend._begin_interval()``; preserves device
        buffer addresses so captured CUDA graphs stay valid.
        """
        step_val = _integer("base_step", base_step, 0)
        self._host_base_step.numpy()[0] = step_val
        wp.copy(self._dev_base_step, self._host_base_step)
        self._dev_prev_counters.zero_()

    def launch_record(
        self,
        *,
        step_counter: Any,
        slots: Any,
        stats: Any,
        v_anode_dev: Any,
        idx_e_anode: int,
        idx_i_anode: int,
        idx_e_wall: int,
        idx_i_wall: int,
        idx_overflow: int,
        idx_invalid: int,
        idx_peak_density: int,
        idx_max_speed2: int,
        charge_per_macro: float,
        dt_s: float,
        neutral_stats: Any | None = None,
        idx_neutral_substeps: int = 0,
        idx_neutral_overflow: int = 0,
    ) -> None:
        """Launch ``record_telemetry_slot_kernel`` on device (CUDA-graph capturable)."""
        has_neutrals = 1 if neutral_stats is not None else 0
        nstats_arr = neutral_stats if neutral_stats is not None else self._dev_dummy_neutral_stats
        wp.launch(
            record_telemetry_slot_kernel,
            dim=1,
            inputs=[
                self._dev_base_step,
                step_counter,
                slots,
                stats,
                v_anode_dev,
                nstats_arr,
                has_neutrals,
                int(idx_e_anode),
                int(idx_i_anode),
                int(idx_e_wall),
                int(idx_i_wall),
                int(idx_overflow),
                int(idx_invalid),
                int(idx_peak_density),
                int(idx_max_speed2),
                int(idx_neutral_substeps),
                int(idx_neutral_overflow),
                float(charge_per_macro),
                float(dt_s),
                self._dev_prev_counters,
                self._dev_buffer,
                self._dev_meta,
                self.capacity,
            ],
            device=self.device,
        )

    def record(self, record: TelemetryRecord) -> None:
        """Append one :class:`TelemetryRecord` directly to the device ring buffer."""
        if not isinstance(record, TelemetryRecord):
            raise PIC2DValidationError(f"record must be a TelemetryRecord, not {type(record).__name__}")
        self._host_row_staging.numpy()[:] = record.to_row()
        wp.copy(self._dev_row_staging, self._host_row_staging)
        wp.launch(
            record_direct_telemetry_slot_kernel,
            dim=1,
            inputs=[self._dev_row_staging, self._dev_buffer, self._dev_meta, self.capacity],
            device=self.device,
        )
        self._cached_write_cursor += 1

    def record_values(
        self,
        *,
        step: int,
        e_alive: int,
        i_alive: int,
        i_discharge_a: float,
        v_anode_v: float,
        i_wall_e_a: float,
        i_wall_i_a: float,
        overflow_flag: bool = False,
        invalid_flag: bool = False,
        peak_density_per_m3: float = 0.0,
        max_speed2_m2_per_s2: float = 0.0,
        neutral_substeps: int = 0,
    ) -> None:
        """Construct and append a :class:`TelemetryRecord` directly from scalar values."""
        self.record(
            TelemetryRecord(
                step=step,
                e_alive=e_alive,
                i_alive=i_alive,
                i_discharge_a=i_discharge_a,
                v_anode_v=v_anode_v,
                i_wall_e_a=i_wall_e_a,
                i_wall_i_a=i_wall_i_a,
                overflow_flag=overflow_flag,
                invalid_flag=invalid_flag,
                peak_density_per_m3=peak_density_per_m3,
                max_speed2_m2_per_s2=max_speed2_m2_per_s2,
                neutral_substeps=neutral_substeps,
            )
        )

    def drain_to_records(self, *, fail_closed: bool | None = None) -> list[TelemetryRecord]:
        """Single batched async D2H copy into pinned host memory + chronological drain."""
        enforce = self.fail_closed_overflow if fail_closed is None else _boolean("fail_closed", fail_closed)

        # Queue both D2H copies into pinned host staging buffers, then synchronize once
        wp.copy(self._host_meta, self._dev_meta)
        wp.copy(self._host_buffer, self._dev_buffer)
        if self.device.is_cuda:
            wp.synchronize_device(self.device)
        self.d2h_bytes += _META_SIZE * 8 + self.capacity * TELEMETRY_STRIDE * 8

        meta = self._host_meta.numpy()
        write_seq = int(meta[_META_WRITE_CURSOR])
        read_seq = int(meta[_META_READ_CURSOR])
        ring_ovf = int(meta[_META_RING_OVERFLOW])

        buf_2d = self._host_buffer.numpy().reshape((self.capacity, TELEMETRY_STRIDE))
        records, dropped, has_part_ovf, has_invalid = _extract_ring_records(
            buf_2d,
            capacity=self.capacity,
            write_seq=write_seq,
            read_seq=read_seq,
            ring_overflow_count=ring_ovf,
        )

        # Acknowledge read cursor and reset ring_overflow_count on device (leaves write_cursor monotonic)
        ack = self._host_meta_ack.numpy()
        ack[0] = write_seq
        ack[1] = 0
        wp.copy(self._dev_meta[1:3], self._host_meta_ack)

        self._cached_write_cursor = write_seq
        self._cached_read_cursor = write_seq
        self._total_drained += len(records)
        self._last_dropped_count = dropped
        if dropped > 0 or ring_ovf > 0:
            self._total_overflow_events += max(dropped, ring_ovf)

        _enforce_drain_checks(
            records=records,
            dropped=dropped,
            ring_ovf=ring_ovf,
            has_part_ovf=has_part_ovf,
            has_invalid=has_invalid,
            capacity=self.capacity,
            enforce=enforce,
        )
        return records


def _extract_ring_records(
    buf_2d: np.ndarray,
    *,
    capacity: int,
    write_seq: int,
    read_seq: int,
    ring_overflow_count: int,
) -> tuple[list[TelemetryRecord], int, bool, bool]:
    """Decode unread ring-buffer slots in exact chronological sequence order."""
    unread = max(0, write_seq - read_seq)
    dropped = max(0, unread - capacity)
    start_seq = read_seq + dropped
    records: list[TelemetryRecord] = []
    has_part_ovf = False
    has_invalid = False
    for seq in range(start_seq, write_seq):
        slot_idx = seq % capacity
        rec = TelemetryRecord.from_row(buf_2d[slot_idx])
        if rec.overflow_flag:
            has_part_ovf = True
        if rec.invalid_flag:
            has_invalid = True
        records.append(rec)
    return records, dropped, has_part_ovf, has_invalid


def _enforce_drain_checks(
    *,
    records: list[TelemetryRecord],
    dropped: int,
    ring_ovf: int,
    has_part_ovf: bool,
    has_invalid: bool,
    capacity: int,
    enforce: bool,
) -> None:
    """Apply fail-closed overflow & stability gates after ring-buffer drain."""
    if not enforce:
        return
    if dropped > 0 or ring_ovf > 0:
        raise PIC2DValidationError(
            f"telemetry ring buffer overflowed (capacity={capacity}, dropped={dropped}, "
            f"overwrite_events={ring_ovf}); increase ring_buffer_slots or reduce host_sync_steps"
        )
    if has_part_ovf:
        steps = [r.step for r in records if r.overflow_flag]
        raise PIC2DValidationError(
            f"device particle or neutral capacity overflow recorded at step(s) {steps}"
        )
    if has_invalid:
        steps = [r.step for r in records if r.invalid_flag]
        raise PIC2DStabilityError(
            f"Courant / invalid particle step recorded at step(s) {steps}"
        )


def create_telemetry_ring_buffer(
    config: AsyncSyncConfig,
    *,
    device: Any | None = None,
) -> CpuTelemetryRingBuffer | DeviceTelemetryRingBuffer:
    """Factory returning a GPU ring buffer when Warp + device are given, else CPU fallback."""
    if not isinstance(config, AsyncSyncConfig):
        raise PIC2DValidationError(f"config must be an AsyncSyncConfig, not {type(config).__name__}")
    if device is None or wp is None:
        return CpuTelemetryRingBuffer(
            capacity=config.ring_buffer_slots,
            fail_closed_overflow=config.fail_closed_overflow,
        )
    return DeviceTelemetryRingBuffer(
        capacity=config.ring_buffer_slots,
        device=device,
        fail_closed_overflow=config.fail_closed_overflow,
    )


# ---------------------------------------------------------------------------
# Reference Finite-Volume Neutral Continuity PDE Stepper & Equivalence Helper
# ---------------------------------------------------------------------------
def step_neutral_continuity_pde(
    density_per_m3: np.ndarray,
    ionization_sink_per_m3: np.ndarray,
    *,
    dt_neutral_s: float,
    dz_m: float,
    u_z_m_per_s: float,
    diffusion_m2_per_s: float,
    anode_feed_flux_per_m2_s: float,
    exit_effusion_speed_m_per_s: float,
    recycle_source_per_m3: np.ndarray | None = None,
) -> np.ndarray:
    """One conservative explicit finite-volume step of the 2D/1D neutral continuity PDE.

    Advances cell-centred neutral density ``n_g(r, z)`` by ``dt_neutral_s`` under:
    * Upwind axial advection at speed ``u_z_m_per_s >= 0`` (anode at ``j = 0``,
      exit at ``j = nz - 1``),
    * Axial Knudsen diffusion ``D * d^2 n / dz^2`` with zero-flux interior walls,
    * Anode feed boundary flux ``anode_feed_flux_per_m2_s / dz_m`` at ``j = 0``,
    * Exit effusion boundary sink ``(exit_effusion_speed_m_per_s / dz_m) * n[:, -1]``,
    * Accumulated plasma ionization depletion ``ionization_sink_per_m3`` and
      optional wall-ion recycling source ``recycle_source_per_m3``.

    All operations are deterministic IEEE-754 float64 array arithmetic with
    positivity clamping, making it ideal for verifying exact bitwise invariance
    under decoupled macro-chunk scheduling.
    """
    n = np.asarray(density_per_m3, dtype=np.float64)
    sink = np.asarray(ionization_sink_per_m3, dtype=np.float64)
    if n.shape != sink.shape:
        raise PIC2DValidationError(f"density shape {n.shape} != ionization_sink shape {sink.shape}")
    if n.ndim not in (1, 2):
        raise PIC2DValidationError(f"density array must be 1D or 2D, got {n.ndim}D")
    dt_n = _finite("dt_neutral_s", dt_neutral_s)
    dz = _finite("dz_m", dz_m)
    if dt_n <= 0.0 or dz <= 0.0:
        raise PIC2DValidationError("dt_neutral_s and dz_m must be positive")
    u_z = _nonnegative("u_z_m_per_s", u_z_m_per_s)
    diff = _nonnegative("diffusion_m2_per_s", diffusion_m2_per_s)
    feed_flux = _nonnegative("anode_feed_flux_per_m2_s", anode_feed_flux_per_m2_s)
    eff_speed = _nonnegative("exit_effusion_speed_m_per_s", exit_effusion_speed_m_per_s)

    n_2d = n[None, :] if n.ndim == 1 else n
    sink_2d = sink[None, :] if sink.ndim == 1 else sink
    nr, nz = n_2d.shape
    inv_dz = 1.0 / dz
    inv_dz2 = inv_dz * inv_dz

    # Upwind axial advection flux divergence: -u_z * (n_j - n_{j-1}) / dz
    adv = np.zeros_like(n_2d)
    if nz > 1 and u_z > 0.0:
        adv[:, 1:] = -u_z * (n_2d[:, 1:] - n_2d[:, :-1]) * inv_dz
    adv[:, 0] += feed_flux * inv_dz
    adv[:, -1] -= eff_speed * n_2d[:, -1] * inv_dz

    # Axial Knudsen diffusion with homogeneous Neumann ends (feed & effusion handled explicitly)
    lap = np.zeros_like(n_2d)
    if nz > 1 and diff > 0.0:
        lap[:, 0] = (n_2d[:, 1] - n_2d[:, 0]) * inv_dz2
        lap[:, -1] = (n_2d[:, -2] - n_2d[:, -1]) * inv_dz2
        if nz > 2:
            lap[:, 1:-1] = (n_2d[:, 2:] - 2.0 * n_2d[:, 1:-1] + n_2d[:, :-2]) * inv_dz2

    updated = n_2d + dt_n * (adv + diff * lap) - sink_2d
    if recycle_source_per_m3 is not None:
        rec = np.asarray(recycle_source_per_m3, dtype=np.float64)
        rec_2d = rec[None, :] if rec.ndim == 1 else rec
        if rec_2d.shape != n_2d.shape:
            raise PIC2DValidationError(f"recycle shape {rec.shape} != density shape {n.shape}")
        updated = updated + rec_2d

    updated = np.maximum(updated, 0.0)
    return updated[0] if n.ndim == 1 else updated


@dataclass(frozen=True, slots=True)
class NeutralEquivalenceReport:
    """Result of verifying decoupled vs coupled neutral substep execution."""

    total_steps: int
    neutral_substep_steps: int
    macro_window_steps: int
    neutral_substeps_executed: int
    coupled_host_syncs: int
    decoupled_host_syncs: int
    sync_reduction_ratio: float
    bitwise_identical: bool
    max_abs_diff: float
    max_rel_diff: float
    substep_global_steps: tuple[int, ...]
    coupled_final_density: np.ndarray
    decoupled_final_density: np.ndarray
    drained_telemetry_records: tuple[TelemetryRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_steps": self.total_steps,
            "neutral_substep_steps": self.neutral_substep_steps,
            "macro_window_steps": self.macro_window_steps,
            "neutral_substeps_executed": self.neutral_substeps_executed,
            "coupled_host_syncs": self.coupled_host_syncs,
            "decoupled_host_syncs": self.decoupled_host_syncs,
            "sync_reduction_ratio": self.sync_reduction_ratio,
            "bitwise_identical": self.bitwise_identical,
            "max_abs_diff": self.max_abs_diff,
            "max_rel_diff": self.max_rel_diff,
            "substep_global_steps": list(self.substep_global_steps),
            "drained_telemetry_count": len(self.drained_telemetry_records),
        }


class DecoupledNeutralSubstepScheduler:
    """Executes and verifies decoupled device-resident neutral substeps.

    Demonstrates and enforces the core Tier 1.3 invariant: executing neutral
    substeps every ``K`` PIC steps **on-device** inside an ``M``-step
    CUDA-graph macro-window (typically ``M = q * K``, or any arbitrary ``M``)
    with a single host sync per ``M`` steps produces **bit-identical** neutral
    density trajectories to syncing the host every ``K`` steps.
    """

    def __init__(
        self,
        neutral_substep_steps: int,
        macro_window_steps: int,
        *,
        ring_buffer_slots: int = 32,
        fail_closed_overflow: bool = True,
    ) -> None:
        self.neutral_substep_steps: int = _integer("neutral_substep_steps", neutral_substep_steps, 1)
        self.macro_window_steps: int = _integer("macro_window_steps", macro_window_steps, 1)
        self.ring_buffer_slots: int = _integer("ring_buffer_slots", ring_buffer_slots, 1)
        self.fail_closed_overflow: bool = _boolean("fail_closed_overflow", fail_closed_overflow)

    def build_plans(
        self,
        *,
        start_step: int = 0,
        n_steps: int,
        diagnostic_steps: Iterable[int] | None = None,
    ) -> tuple[SyncSchedulePlan, SyncSchedulePlan]:
        """Return ``(coupled_plan, decoupled_plan)`` covering the exact same step window."""
        diag_tuple = tuple(diagnostic_steps) if diagnostic_steps is not None else None
        coupled = SyncSchedulePlan.plan_window(
            start_step=start_step,
            n_steps=n_steps,
            host_sync_steps=self.neutral_substep_steps,
            neutral_substep_steps=self.neutral_substep_steps,
            diagnostic_steps=diag_tuple,
        )
        decoupled = SyncSchedulePlan.plan_window(
            start_step=start_step,
            n_steps=n_steps,
            host_sync_steps=self.macro_window_steps,
            neutral_substep_steps=self.neutral_substep_steps,
            diagnostic_steps=diag_tuple,
        )
        return coupled, decoupled

    def run_plan(
        self,
        plan: SyncSchedulePlan,
        *,
        initial_state: Any,
        clone_state: Callable[[Any], Any],
        create_sinks: Callable[[], Any],
        accumulate_step_sinks: Callable[[Any, int, Any], None],
        advance_neutral: Callable[[Any, Any, int], tuple[Any, np.ndarray]],
        telemetry_ring: CpuTelemetryRingBuffer | None = None,
        telemetry_builder: Callable[[int, Any, np.ndarray, int], TelemetryRecord] | None = None,
    ) -> tuple[Any, list[tuple[int, np.ndarray]], list[TelemetryRecord]]:
        """Execute a :class:`SyncSchedulePlan` using caller-supplied neutral callbacks.

        Parameters
        ----------
        plan:
            Schedule of macro-chunks to execute.
        initial_state:
            Initial neutral state object (array or structured state).
        clone_state:
            Deep-copy function so execution never mutates the caller's input.
        create_sinks:
            Factory creating a zeroed per-substep plasma sink accumulator.
        accumulate_step_sinks:
            Called on every PIC step ``(sinks, global_step_0based, current_state)``.
        advance_neutral:
            Called on-device at every neutral substep
            ``(state, sinks, completed_step_1based) -> (new_state, density_snapshot)``.
            Must consume and reset ``sinks`` (or the scheduler resets them after).
        telemetry_ring:
            Optional ring buffer populated at every telemetry step inside each
            macro-chunk and drained once per host sync.
        telemetry_builder:
            Optional callable ``(completed_step, state, last_density, substep_count) -> TelemetryRecord``.
        """
        state = clone_state(initial_state)
        sinks = create_sinks()
        trajectory: list[tuple[int, np.ndarray]] = []
        drained_all: list[TelemetryRecord] = []
        last_density: np.ndarray | None = None
        substeps_done = 0

        for chunk in plan.chunks:
            if telemetry_ring is not None:
                telemetry_ring.reset_interval(base_step=chunk.start_step)

            neutral_set = set(chunk.neutral_substep_steps)
            telemetry_set = set(chunk.telemetry_record_steps)

            # On-device macro-chunk execution: zero host syncs inside this loop
            for step_0 in range(chunk.start_step, chunk.end_step):
                completed_step = step_0 + 1
                accumulate_step_sinks(sinks, step_0, state)

                if completed_step in neutral_set:
                    state, density = advance_neutral(state, sinks, completed_step)
                    density_copy = np.array(density, dtype=np.float64, copy=True)
                    trajectory.append((completed_step, density_copy))
                    last_density = density_copy
                    substeps_done += 1
                    sinks = create_sinks()

                if telemetry_ring is not None and completed_step in telemetry_set:
                    if telemetry_builder is not None:
                        rec = telemetry_builder(
                            completed_step,
                            state,
                            last_density if last_density is not None else np.zeros(0, dtype=np.float64),
                            substeps_done,
                        )
                    else:
                        peak_n = float(np.max(last_density)) if (last_density is not None and last_density.size) else 0.0
                        rec = TelemetryRecord(
                            step=completed_step,
                            e_alive=0,
                            i_alive=0,
                            i_discharge_a=0.0,
                            v_anode_v=0.0,
                            i_wall_e_a=0.0,
                            i_wall_i_a=0.0,
                            overflow_flag=False,
                            invalid_flag=False,
                            peak_density_per_m3=peak_n,
                            max_speed2_m2_per_s2=0.0,
                            neutral_substeps=substeps_done,
                        )
                    telemetry_ring.record(rec)

            # Single host sync at chunk.end_step
            if telemetry_ring is not None:
                drained_all.extend(telemetry_ring.drain_to_records())

        return state, trajectory, drained_all

    def verify_equivalence(
        self,
        *,
        start_step: int = 0,
        n_steps: int,
        initial_state: Any,
        clone_state: Callable[[Any], Any],
        create_sinks: Callable[[], Any],
        accumulate_step_sinks: Callable[[Any, int, Any], None],
        advance_neutral: Callable[[Any, Any, int], tuple[Any, np.ndarray]],
        diagnostic_steps: Iterable[int] | None = None,
    ) -> NeutralEquivalenceReport:
        """Compare coupled (sync every ``K``) vs decoupled (sync every ``M``) trajectories."""
        coupled_plan, decoupled_plan = self.build_plans(
            start_step=start_step,
            n_steps=n_steps,
            diagnostic_steps=diagnostic_steps,
        )

        # Ensure ring buffer is large enough when fail_closed_overflow is active
        ring_slots = max(self.ring_buffer_slots, decoupled_plan.max_telemetry_slots_per_chunk)
        ring = CpuTelemetryRingBuffer(
            capacity=ring_slots,
            fail_closed_overflow=self.fail_closed_overflow,
        )

        _, coupled_traj, _ = self.run_plan(
            coupled_plan,
            initial_state=initial_state,
            clone_state=clone_state,
            create_sinks=create_sinks,
            accumulate_step_sinks=accumulate_step_sinks,
            advance_neutral=advance_neutral,
            telemetry_ring=None,
        )
        _, decoupled_traj, drained = self.run_plan(
            decoupled_plan,
            initial_state=initial_state,
            clone_state=clone_state,
            create_sinks=create_sinks,
            accumulate_step_sinks=accumulate_step_sinks,
            advance_neutral=advance_neutral,
            telemetry_ring=ring,
        )

        coupled_steps = tuple(step for step, _ in coupled_traj)
        decoupled_steps = tuple(step for step, _ in decoupled_traj)
        if coupled_steps != decoupled_steps:
            raise PIC2DValidationError(
                f"neutral substep alignment mismatch: coupled={coupled_steps} vs decoupled={decoupled_steps}"
            )

        bitwise = True
        max_abs = 0.0
        max_rel = 0.0
        for (_, c_arr), (_, d_arr) in zip(coupled_traj, decoupled_traj, strict=True):
            if not np.array_equal(c_arr, d_arr):
                bitwise = False
            diff = np.abs(c_arr - d_arr)
            if diff.size:
                step_abs = float(np.max(diff))
                max_abs = max(max_abs, step_abs)
                denom = np.maximum(np.abs(c_arr), 1.0e-300)
                max_rel = max(max_rel, float(np.max(diff / denom)))

        coupled_final = coupled_traj[-1][1] if coupled_traj else np.zeros(0, dtype=np.float64)
        decoupled_final = decoupled_traj[-1][1] if decoupled_traj else np.zeros(0, dtype=np.float64)
        ratio = (
            float(coupled_plan.host_sync_count) / float(decoupled_plan.host_sync_count)
            if decoupled_plan.host_sync_count > 0
            else 1.0
        )

        return NeutralEquivalenceReport(
            total_steps=n_steps,
            neutral_substep_steps=self.neutral_substep_steps,
            macro_window_steps=self.macro_window_steps,
            neutral_substeps_executed=len(coupled_traj),
            coupled_host_syncs=coupled_plan.host_sync_count,
            decoupled_host_syncs=decoupled_plan.host_sync_count,
            sync_reduction_ratio=ratio,
            bitwise_identical=bitwise,
            max_abs_diff=max_abs,
            max_rel_diff=max_rel,
            substep_global_steps=coupled_steps,
            coupled_final_density=coupled_final,
            decoupled_final_density=decoupled_final,
            drained_telemetry_records=tuple(drained),
        )

    def verify_pde_equivalence(
        self,
        *,
        initial_density_per_m3: np.ndarray,
        n_steps: int,
        dt_pic_s: float,
        dz_m: float,
        u_z_m_per_s: float,
        diffusion_m2_per_s: float,
        anode_feed_flux_per_m2_s: float,
        exit_effusion_speed_m_per_s: float,
        ionization_rate_per_s: float | np.ndarray,
        recycle_fraction: float = 0.0,
        start_step: int = 0,
        diagnostic_steps: Iterable[int] | None = None,
    ) -> NeutralEquivalenceReport:
        """Convenience verifier using :func:`step_neutral_continuity_pde` with plasma-coupled sinks."""
        init_n = np.array(initial_density_per_m3, dtype=np.float64, copy=True)
        rate = np.broadcast_to(np.asarray(ionization_rate_per_s, dtype=np.float64), init_n.shape).copy()
        dt_pic = _finite("dt_pic_s", dt_pic_s)
        if dt_pic <= 0.0:
            raise PIC2DValidationError("dt_pic_s must be positive")
        rec_frac = _nonnegative("recycle_fraction", recycle_fraction)
        dt_neutral = dt_pic * self.neutral_substep_steps

        def _clone(arr: np.ndarray) -> np.ndarray:
            return arr.copy()

        def _create_sinks() -> dict[str, np.ndarray]:
            return {
                "ionization": np.zeros_like(init_n),
                "recycle": np.zeros_like(init_n),
            }

        def _accumulate(sinks: dict[str, np.ndarray], step_0: int, density: np.ndarray) -> None:
            # Weakly time-varying plasma modulation to exercise step-index dependence
            mod = 1.0 + 0.1 * np.sin(0.05 * float(step_0))
            step_iz = rate * mod * density * dt_pic
            sinks["ionization"] += step_iz
            if rec_frac > 0.0:
                sinks["recycle"] += rec_frac * step_iz

        def _advance(
            density: np.ndarray,
            sinks: dict[str, np.ndarray],
            completed_step: int,
        ) -> tuple[np.ndarray, np.ndarray]:
            del completed_step
            next_n = step_neutral_continuity_pde(
                density,
                sinks["ionization"],
                dt_neutral_s=dt_neutral,
                dz_m=dz_m,
                u_z_m_per_s=u_z_m_per_s,
                diffusion_m2_per_s=diffusion_m2_per_s,
                anode_feed_flux_per_m2_s=anode_feed_flux_per_m2_s,
                exit_effusion_speed_m_per_s=exit_effusion_speed_m_per_s,
                recycle_source_per_m3=sinks["recycle"] if rec_frac > 0.0 else None,
            )
            return next_n, next_n

        return self.verify_equivalence(
            start_step=start_step,
            n_steps=n_steps,
            initial_state=init_n,
            clone_state=_clone,
            create_sinks=_create_sinks,
            accumulate_step_sinks=_accumulate,
            advance_neutral=_advance,
            diagnostic_steps=diagnostic_steps,
        )


__all__ = [
    "TELEMETRY_FIELDS",
    "TELEMETRY_STRIDE",
    "TEL_E_ALIVE",
    "TEL_INVALID_FLAG",
    "TEL_I_ALIVE",
    "TEL_I_DISCHARGE",
    "TEL_I_WALL_E",
    "TEL_I_WALL_I",
    "TEL_MAX_SPEED2",
    "TEL_NEUTRAL_SUBSTEPS",
    "TEL_OVERFLOW_FLAG",
    "TEL_PEAK_DENSITY",
    "TEL_STEP",
    "TEL_V_ANODE",
    "AsyncSyncConfig",
    "CpuTelemetryRingBuffer",
    "DecoupledNeutralSubstepScheduler",
    "DeviceTelemetryRingBuffer",
    "NeutralEquivalenceReport",
    "SyncMacroChunk",
    "SyncSchedulePlan",
    "TelemetryRecord",
    "create_telemetry_ring_buffer",
    "step_neutral_continuity_pde",
]

if wp is not None:
    __all__.extend([
        "record_direct_telemetry_slot_kernel",
        "record_telemetry_slot_kernel",
    ])
