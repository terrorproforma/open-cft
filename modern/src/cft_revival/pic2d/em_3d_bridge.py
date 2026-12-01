"""Production integration bridge for Tier 2.3 (Darwin EM) & Tier 2.4 (3D3V Multi-Rank PIC).

Provides two self-contained production coupling drivers:

1. :class:`DarwinEMCoupler`:
   Wraps :class:`~cft_revival.pic2d.darwin_em.DarwinEMSolver` for seamless coupling
   with :class:`~cft_revival.pic2d.simulation.Simulation` and
   :class:`~cft_revival.pic2d.warp_backend.WarpBackend`.  Holds the static external
   magnetic field baseline ``(b_r_ext, b_z_ext)`` (host numpy + optional Warp device
   copies), deposits multi-species ``(J_r, J_theta, J_z)`` currents from a
   :class:`~cft_revival.pic2d.simulation.SimulationState` (or directly on-device from
   a compacted :class:`WarpBackend`), solves self-consistent
   ``(B_r_self, B_theta_self, B_z_self, E_theta_ind)``, and updates ``backend.b_r``
   and ``backend.b_z`` **in-place via ``wp.copy``** (``B_total = B_ext + B_self``)
   so captured CUDA graphs never invalidate.  Includes JSONL telemetry formatting
   and lossless checkpoint ``export_state`` / ``load_state`` for ``a_theta_prev``.

2. :class:`Azimuthal3DMultiRankRunner`:
   End-to-end 3D3V electrostatic PIC loop combining
   :class:`~cft_revival.pic2d.azimuthal_3d.AzimuthalPoisson3D`
   (``m = 0 .. max_mode``) with
   :class:`~cft_revival.pic2d.domain_decomp.AxialDomainDecomposition`
   (``num_ranks`` axial slabs over any
   :class:`~cft_revival.pic2d.domain_decomp.CommunicatorBackend`, defaulting to
   :class:`~cft_revival.pic2d.domain_decomp.LocalInMemoryCommunicator`),
   full 3D3V relativistic cylindrical Boris push ``(r, z, theta, vr, vt, vz)``
   with exact axis regularity and periodic ``theta`` wrapping, additive
   ``fold_charge_halos``, ghost-cell ``exchange_field_halos``, lossless
   ``migrate_particles``, dynamic histogram-based load balancing, and live
   azimuthal spoke mode energy spectrum diagnostics via
   :func:`~cft_revival.pic2d.azimuthal_3d.azimuthal_mode_energies`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite, pi
from numbers import Real
from typing import Any, Literal

import numpy as np

from . import kernels
from .azimuthal_3d import (
    AzimuthalModeConfig,
    AzimuthalPoisson3D,
    _trilinear_indices_and_weights,
    azimuthal_mode_energies,
)
from .darwin_em import (
    DarwinEMConfig,
    DarwinEMSolver,
    DarwinFieldResult,
    combine_total_magnetic_field,
    deposit_multispecies_current_cpu,
    full_box_shape_volumes,
)
from .domain_decomp import (
    AxialDomainDecomposition,
    CommunicatorBackend,
    DomainDecompConfig,
    LocalInMemoryCommunicator,
    SubdomainSlab,
    compute_balanced_splits,
    load_imbalance,
)
from .fields import MagneticFieldMap
from .mesh import MeshMasks
from .models import (
    LIGHT_SPEED_M_PER_S,
    BoundaryPotentials,
    Grid2D,
    PIC2DStabilityError,
    PIC2DValidationError,
    ParticleArrays,
    Species2D,
    electron_species,
    xenon_ion_species,
)
from .simulation import SimulationState

try:
    import warp as wp
except (ImportError, RuntimeError):  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]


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


def _validate_node_array(name: str, array: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(array, dtype=np.float64)
    if arr.shape != shape:
        raise PIC2DValidationError(f"{name} must have shape {shape}, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise PIC2DValidationError(f"{name} must contain only finite values")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _wrap_theta(theta_rad: np.ndarray, theta_span_rad: float) -> np.ndarray:
    wrapped = np.mod(np.asarray(theta_rad, dtype=np.float64), theta_span_rad)
    return np.where(wrapped >= theta_span_rad, 0.0, wrapped)


def _is_warp_backend(obj: Any) -> bool:
    if wp is None or obj is None:
        return False
    return (
        hasattr(obj, "b_r")
        and hasattr(obj, "b_z")
        and hasattr(obj, "device")
        and isinstance(obj.b_r, wp.array)
        and isinstance(obj.b_z, wp.array)
    )


def _resolve_warp_device(device: Any | None) -> Any | None:
    if device is None or wp is None:
        return None
    wp.init()
    if isinstance(device, str):
        return wp.get_device(device)
    return device


# ---------------------------------------------------------------------------
# Tier 2.3: Darwin EM Production Coupler
# ---------------------------------------------------------------------------


class DarwinEMCoupler:
    """Production bridge coupling :class:`DarwinEMSolver` to ``Simulation`` / ``WarpBackend``.

    Maintains the static applied magnetic field ``(b_r_ext, b_z_ext)`` (host numpy
    arrays plus optional Warp device baseline copies), deposits total plasma
    current ``(J_r, J_theta, J_z)`` from electrons and ions, solves self-consistent
    Darwin fields ``(B_r_self, B_theta_self, B_z_self, E_theta_ind)``, and updates
    live backends without invalidating captured CUDA graphs.
    """

    def __init__(
        self,
        grid_or_masks: Grid2D | MeshMasks,
        b_r_ext: np.ndarray,
        b_z_ext: np.ndarray,
        config: DarwinEMConfig | None = None,
        *,
        device: Any | None = None,
    ) -> None:
        self._masks_or_grid: Grid2D | MeshMasks = grid_or_masks
        self.solver = DarwinEMSolver(grid_or_masks, config=config)
        self.grid: Grid2D = self.solver.grid
        self.masks: MeshMasks | None = self.solver.masks
        self.config: DarwinEMConfig = self.solver.config

        shape = self.grid.node_shape
        self.b_r_ext: np.ndarray = _validate_node_array("b_r_ext", b_r_ext, shape).copy()
        self.b_z_ext: np.ndarray = _validate_node_array("b_z_ext", b_z_ext, shape).copy()
        if np.any(self.b_r_ext[0, :] != 0.0):
            raise PIC2DValidationError("b_r_ext must vanish on the axis (r = 0)")

        self.device: Any | None = _resolve_warp_device(device)
        self.b_r_ext_dev: Any | None = None
        self.b_z_ext_dev: Any | None = None
        if self.device is not None and wp is not None:
            self.b_r_ext_dev = wp.array(self.b_r_ext.ravel(), dtype=wp.float64, device=self.device)
            self.b_z_ext_dev = wp.array(self.b_z_ext.ravel(), dtype=wp.float64, device=self.device)

        self._last_result: DarwinFieldResult | None = None
        self._last_currents: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._species_cache: dict[float, tuple[Species2D, Species2D]] = {}
        self._gpu_cur_buffers: dict[str, Any] | None = None

    @classmethod
    def from_field_map(
        cls,
        grid_or_masks: Grid2D | MeshMasks,
        field: MagneticFieldMap,
        config: DarwinEMConfig | None = None,
        *,
        device: Any | None = None,
    ) -> "DarwinEMCoupler":
        """Construct a coupler directly from a :class:`MagneticFieldMap`."""

        return cls(grid_or_masks, field.b_r_t, field.b_z_t, config=config, device=device)

    @classmethod
    def from_simulation(
        cls,
        sim: Any,
        config: DarwinEMConfig | None = None,
    ) -> "DarwinEMCoupler":
        """Construct a coupler bound to a live :class:`Simulation` instance."""

        backend_dev = getattr(getattr(sim, "backend", None), "device", None)
        return cls(sim.masks, sim.field.b_r_t, sim.field.b_z_t, config=config, device=backend_dev)

    @property
    def last_result(self) -> DarwinFieldResult | None:
        return self._last_result

    @property
    def last_currents(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        return self._last_currents

    @property
    def step_count(self) -> int:
        return self.solver.step_count

    def _species_pair(self, macro_weight: float) -> tuple[Species2D, Species2D]:
        w = _positive_real("macro_weight", macro_weight)
        cached = self._species_cache.get(w)
        if cached is None:
            cached = (electron_species(w), xenon_ion_species(w))
            self._species_cache[w] = cached
        return cached

    def total_magnetic_field(
        self,
        result: DarwinFieldResult | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(B_r_total, B_theta_total, B_z_total) = B_ext + B_self``."""

        res = self._last_result if result is None else result
        if res is None:
            return (
                self.b_r_ext.copy(),
                np.zeros_like(self.b_r_ext),
                self.b_z_ext.copy(),
            )
        b_r_tot, b_t_tot, b_z_tot = combine_total_magnetic_field(self.b_r_ext, self.b_z_ext, res)
        b_r_tot[0, :] = 0.0
        return b_r_tot, b_t_tot, b_z_tot

    def apply_to_backend(
        self,
        backend: Any,
        result: DarwinFieldResult,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Write ``B_total = B_ext + B_self`` to ``WarpBackend`` (in-place ``wp.copy``) or ``CPUBackend``."""

        target = backend.backend if (hasattr(backend, "backend") and not _is_warp_backend(backend)) else backend
        b_r_tot, b_t_tot, b_z_tot = self.total_magnetic_field(result)

        if _is_warp_backend(target):
            assert wp is not None
            dev = target.device
            b_r_flat = np.ascontiguousarray(b_r_tot, dtype=np.float64).ravel()
            b_z_flat = np.ascontiguousarray(b_z_tot, dtype=np.float64).ravel()
            if b_r_flat.size != int(target.b_r.shape[0]) or b_z_flat.size != int(target.b_z.shape[0]):
                raise PIC2DValidationError(
                    f"backend B-field length ({target.b_r.shape[0]}) does not match coupler grid ({b_r_flat.size})"
                )
            # In-place wp.copy preserves device pointers -> zero CUDA graph recaptures!
            wp.copy(target.b_r, wp.array(b_r_flat, dtype=wp.float64, device=dev))
            wp.copy(target.b_z, wp.array(b_z_flat, dtype=wp.float64, device=dev))
            b_r_f32 = getattr(target, "b_r_f32", None)
            b_z_f32 = getattr(target, "b_z_f32", None)
            if b_r_f32 is not None and b_z_f32 is not None:
                wp.copy(b_r_f32, wp.array(b_r_flat.astype(np.float32), dtype=wp.float32, device=dev))
                wp.copy(b_z_f32, wp.array(b_z_flat.astype(np.float32), dtype=wp.float32, device=dev))
            return b_r_tot, b_t_tot, b_z_tot

        if hasattr(target, "set_magnetic_field") and callable(target.set_magnetic_field):
            target.set_magnetic_field(b_r_tot, b_z_tot, b_t_tot)
            return b_r_tot, b_t_tot, b_z_tot

        if hasattr(target, "field") and isinstance(target.field, MagneticFieldMap):
            target.field = MagneticFieldMap(
                grid=self.grid,
                b_r_t=b_r_tot,
                b_z_t=b_z_tot,
                provenance=target.field.provenance,
            )
            return b_r_tot, b_t_tot, b_z_tot

        raise PIC2DValidationError(
            f"unsupported update_backend of type {type(backend).__name__}: "
            "expected WarpBackend, WarpAzimuthal3DEngine, Azimuthal3DMultiRankRunner, CPUBackend, or Simulation"
        )

    def step_from_state(
        self,
        state: SimulationState,
        dt_s: float,
        *,
        macro_weight: float,
        update_backend: Any | None = None,
        sigma_p_s_per_m: np.ndarray | float | None = None,
        update_state: bool = True,
    ) -> DarwinFieldResult:
        """Deposit electron + ion currents from ``state``, solve Darwin EM, and optionally update backend in-place."""

        dt = _positive_real("dt_s", dt_s)
        e_sp, i_sp = self._species_pair(macro_weight)
        j_r, j_theta, j_z = deposit_multispecies_current_cpu(
            self._masks_or_grid,
            ((e_sp, state.electrons), (i_sp, state.ions)),
        )
        self._last_currents = (j_r, j_theta, j_z)
        result = self.solver.solve(
            j_r,
            j_theta,
            j_z,
            dt_s=dt,
            sigma_p_s_per_m=sigma_p_s_per_m,
            update_state=update_state,
        )
        self._last_result = result
        if update_backend is not None:
            self.apply_to_backend(update_backend, result)
        return result

    def step_from_warp_backend(
        self,
        backend: Any,
        dt_s: float,
        *,
        macro_weight: float | None = None,
        sigma_p_s_per_m: np.ndarray | float | None = None,
        update_state: bool = True,
    ) -> DarwinFieldResult:
        """Deposit currents directly on GPU via ``deposit_current_j_rz_theta_kernel``, solve Darwin EM, and update ``backend`` in-place.

        Avoids downloading full particle arrays to the host (transfers only the
        ``(nr+1, nz+1)`` current maps) while keeping captured CUDA graphs intact.
        """

        if not _is_warp_backend(backend):
            raise PIC2DValidationError("step_from_warp_backend requires a WarpBackend instance")
        assert wp is not None
        from .darwin_em import deposit_current_j_rz_theta_kernel

        dt = _positive_real("dt_s", dt_s)
        w = float(backend.config.macro_weight) if macro_weight is None else _positive_real("macro_weight", macro_weight)
        e_sp, i_sp = self._species_pair(w)

        # Ensure device particle arrays are compacted (alive == bound, slots[0..alive) all live).
        backend.flush()
        dev = backend.device
        shape = self.grid.node_shape
        node_count = int(np.prod(shape))
        nr, nz = self.grid.cell_shape

        if self._gpu_cur_buffers is None or self._gpu_cur_buffers["device"] != dev:
            shape_vol = (
                self.masks.shape_volume_m3
                if self.masks is not None
                else full_box_shape_volumes(self.grid)
            )
            inv_vol = np.where(shape_vol > 0.0, 1.0 / np.where(shape_vol > 0.0, shape_vol, 1.0), 0.0)
            self._gpu_cur_buffers = {
                "device": dev,
                "inv_vol": wp.array(np.ascontiguousarray(inv_vol, dtype=np.float64).ravel(), dtype=wp.float64, device=dev),
                "j_r": wp.zeros(node_count, dtype=wp.float64, device=dev),
                "j_theta": wp.zeros(node_count, dtype=wp.float64, device=dev),
                "j_z": wp.zeros(node_count, dtype=wp.float64, device=dev),
            }
        buf = self._gpu_cur_buffers
        buf["j_r"].zero_()
        buf["j_theta"].zero_()
        buf["j_z"].zero_()

        use_w = 1 if bool(getattr(backend, "weighted_particles", False)) else 0
        has_ion_q = 1 if bool(getattr(backend, "_has_ion_charge_states", False)) else 0
        for sp_key, sp_def, use_q in (("e", e_sp, 0), ("i", i_sp, has_ion_q)):
            dev_sp = backend.species[sp_key]
            count = int(dev_sp.alive)
            if count <= 0:
                continue
            wp.launch(
                deposit_current_j_rz_theta_kernel,
                dim=count,
                inputs=[
                    dev_sp.r,
                    dev_sp.z,
                    dev_sp.vr,
                    dev_sp.vt,
                    dev_sp.vz,
                    dev_sp.weight_mult,
                    dev_sp.charge_state,
                    use_w,
                    use_q,
                    count,
                    float(sp_def.charge_c * sp_def.macro_weight),
                    float(self.grid.dr_m),
                    float(self.grid.dz_m),
                    float(self.grid.geometry.z_min_m),
                    nr,
                    nz,
                    buf["inv_vol"],
                    buf["j_r"],
                    buf["j_theta"],
                    buf["j_z"],
                ],
                device=dev,
            )

        j_r = buf["j_r"].numpy().reshape(shape).copy()
        j_theta = buf["j_theta"].numpy().reshape(shape).copy()
        j_z = buf["j_z"].numpy().reshape(shape).copy()
        self._last_currents = (j_r, j_theta, j_z)

        result = self.solver.solve(
            j_r,
            j_theta,
            j_z,
            dt_s=dt,
            sigma_p_s_per_m=sigma_p_s_per_m,
            update_state=update_state,
        )
        self._last_result = result
        self.apply_to_backend(backend, result)
        return result

    def telemetry_dict(self, result: DarwinFieldResult | None = None) -> dict[str, float]:
        """Format Darwin self-field telemetry for live JSONL logging."""

        res = self._last_result if result is None else result
        if res is None:
            return {
                "darwin_max_b_self_mt": 0.0,
                "darwin_max_b_theta_mt": 0.0,
                "darwin_max_e_theta_v_m": 0.0,
                "darwin_magnetic_energy_uj": 0.0,
                "darwin_clamped_nodes": 0.0,
            }
        max_b_theta_t = float(np.max(np.abs(res.b_theta_self))) if res.b_theta_self.size else 0.0
        max_e_theta = float(np.max(np.abs(res.e_theta_ind))) if res.e_theta_ind.size else 0.0
        return {
            "darwin_max_b_self_mt": float(res.max_b_self_t * 1.0e3),
            "darwin_max_b_theta_mt": float(max_b_theta_t * 1.0e3),
            "darwin_max_e_theta_v_m": float(max_e_theta),
            "darwin_magnetic_energy_uj": float(res.magnetic_energy_j * 1.0e6),
            "darwin_clamped_nodes": float(res.clamped_nodes),
        }

    def export_state(self) -> dict[str, Any]:
        """Export internal Darwin history (``a_theta_prev``, ``b_theta_prev``, ``step_count``) for lossless checkpoints."""

        return {
            "a_theta_prev": self.solver.prev_a_theta,
            "b_theta_prev": self.solver.prev_b_theta,
            "step_count": int(self.solver.step_count),
            "config": self.config.to_dict(),
        }

    def load_state(self, payload: Mapping[str, Any]) -> None:
        """Restore internal Darwin history from a checkpoint dictionary produced by :meth:`export_state`."""

        if not isinstance(payload, Mapping):
            raise PIC2DValidationError(f"load_state expects a mapping, got {type(payload).__name__}")
        if "a_theta_prev" not in payload:
            raise PIC2DValidationError("Darwin checkpoint payload missing required key 'a_theta_prev'")
        shape = self.grid.node_shape
        a_prev = _validate_node_array("a_theta_prev", payload["a_theta_prev"], shape)
        self.solver._prev_a_theta = a_prev.copy()

        if "b_theta_prev" in payload:
            b_prev = _validate_node_array("b_theta_prev", payload["b_theta_prev"], shape)
            self.solver._prev_b_theta = b_prev.copy()
        else:
            self.solver._prev_b_theta = np.zeros(shape, dtype=np.float64)

        if "step_count" in payload:
            sc = payload["step_count"]
            if isinstance(sc, (bool, np.bool_)) or not isinstance(sc, (int, np.integer)) or int(sc) < 0:
                raise PIC2DValidationError("step_count must be a non-negative integer")
            self.solver._step_count = int(sc)


# ---------------------------------------------------------------------------
# Tier 2.4: 3D3V Azimuthal-Mode + Multi-Rank Domain-Decomposed PIC Runner
# ---------------------------------------------------------------------------


def boris_push_3d(
    vr: np.ndarray,
    vt: np.ndarray,
    vz: np.ndarray,
    er: np.ndarray,
    et: np.ndarray,
    ez: np.ndarray,
    br: np.ndarray,
    bt: np.ndarray,
    bz: np.ndarray,
    charge_c: float | np.ndarray,
    mass_kg: float,
    dt_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full 3D3V relativistic Boris push with ``E = (er, et, ez)`` and ``B = (br, bt, bz)``."""

    if vr.size == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy()

    c2 = LIGHT_SPEED_M_PER_S**2
    speed2 = vr * vr + vt * vt + vz * vz
    if np.any(speed2 >= c2):
        raise PIC2DValidationError("boris_push_3d input velocity is superluminal")

    gamma = 1.0 / np.sqrt(1.0 - speed2 / c2)
    ur = gamma * vr
    ut = gamma * vt
    uz = gamma * vz

    half_kick = charge_c * dt_s / (2.0 * mass_kg)
    um_r = ur + half_kick * er
    um_t = ut + half_kick * et
    um_z = uz + half_kick * ez

    gamma_m = np.sqrt(1.0 + (um_r * um_r + um_t * um_t + um_z * um_z) / c2)
    b_coeff = half_kick / gamma_m
    tr = b_coeff * br
    tt = b_coeff * bt
    tz = b_coeff * bz
    t2 = tr * tr + tt * tt + tz * tz
    inv_1pt2 = 2.0 / (1.0 + t2)
    sr = inv_1pt2 * tr
    st = inv_1pt2 * tt
    sz = inv_1pt2 * tz

    # u' = u- + u- x t
    up_r = um_r + (um_t * tz - um_z * tt)
    up_t = um_t + (um_z * tr - um_r * tz)
    up_z = um_z + (um_r * tt - um_t * tr)

    # u+ = u- + u' x s
    u_pr = um_r + (up_t * sz - up_z * st)
    u_pt = um_t + (up_z * sr - up_r * sz)
    u_pz = um_z + (up_r * st - up_t * sr)

    un_r = u_pr + half_kick * er
    un_t = u_pt + half_kick * et
    un_z = u_pz + half_kick * ez

    gamma_n = np.sqrt(1.0 + (un_r * un_r + un_t * un_t + un_z * un_z) / c2)
    return un_r / gamma_n, un_t / gamma_n, un_z / gamma_n


def advance_positions_3d(
    r_m: np.ndarray,
    z_m: np.ndarray,
    theta_rad: np.ndarray,
    vr: np.ndarray,
    vt: np.ndarray,
    vz: np.ndarray,
    dt_s: float,
    theta_span_rad: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Axis-regular 3D cylindrical position advance with periodic ``theta`` wrapping.

    Advances in the local meridional Cartesian frame ``(x = r + vr*dt, y = vt*dt)``,
    recovers ``r_new = hypot(x, y)``, increments ``theta_new = (theta + atan2(y, x)) mod theta_span``,
    and orthogonally rotates ``(vr, vt)`` into the updated meridional frame.
    """

    if r_m.size == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy(), empty.copy(), empty.copy(), empty.copy()

    x = r_m + vr * dt_s
    y = vt * dt_s
    r_new = np.hypot(x, y)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos_a = np.where(r_new > 0.0, x / r_new, 1.0)
        sin_a = np.where(r_new > 0.0, y / r_new, 0.0)
    dtheta = np.where(r_new > 0.0, np.arctan2(y, x), 0.0)
    vr_new = vr * cos_a + vt * sin_a
    vt_new = -vr * sin_a + vt * cos_a
    z_new = z_m + vz * dt_s
    theta_new = _wrap_theta(theta_rad + dtheta, theta_span_rad)
    return r_new, z_new, theta_new, vr_new, vt_new, vz.copy()


def _gather_local_field_3d(
    grid: Grid2D,
    slab: SubdomainSlab,
    e_r_loc: np.ndarray,
    e_t_loc: np.ndarray,
    e_z_loc: np.ndarray,
    r_m: np.ndarray,
    z_m: np.ndarray,
    theta_rad: np.ndarray,
    *,
    sector_fraction: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact local-slab trilinear 3D gather matching global ``gather_field_3d_cpu`` bit-for-bit."""

    if r_m.size == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy()

    n_theta = e_r_loc.shape[2]
    i, j_global, k0, k1, (w000, w100, w010, w110, w001, w101, w011, w111) = _trilinear_indices_and_weights(
        grid, r_m, z_m, theta_rad, n_theta=n_theta, sector_fraction=sector_fraction
    )
    j = j_global - slab.local_node_start
    if np.any(j < 0) or np.any(j + 1 >= slab.local_node_count):
        raise PIC2DValidationError(
            f"rank {slab.rank} has particles outside its local slab+halo window "
            f"[{slab.local_node_start}, {slab.local_node_end}); call migrate_particles first"
        )

    def _interp(arr: np.ndarray) -> np.ndarray:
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

    return _interp(e_r_loc), _interp(e_t_loc), _interp(e_z_loc)


def _gather_local_field_2d(
    grid: Grid2D,
    slab: SubdomainSlab,
    field_loc: np.ndarray,
    r_m: np.ndarray,
    z_m: np.ndarray,
) -> np.ndarray:
    """Exact local-slab bilinear 2D gather matching global ``kernels.gather_nodes`` bit-for-bit."""

    if r_m.size == 0:
        return np.zeros(0, dtype=np.float64)
    i, j_global, (w00, w10, w01, w11) = kernels.bilinear_weights(grid, r_m, z_m)
    j = j_global - slab.local_node_start
    if np.any(j < 0) or np.any(j + 1 >= slab.local_node_count):
        raise PIC2DValidationError(
            f"rank {slab.rank} has particles outside its local 2D field slab window"
        )
    return (
        w00 * field_loc[i, j]
        + w10 * field_loc[i + 1, j]
        + w01 * field_loc[i, j + 1]
        + w11 * field_loc[i + 1, j + 1]
    )


def _species_particle_charge(species: Species2D, particles: ParticleArrays) -> float | np.ndarray:
    q_scalar = float(species.charge_c * species.macro_weight)
    if particles.weight_mult is None and particles.charge_state is None:
        return q_scalar
    q_vec = np.full(particles.count, q_scalar, dtype=np.float64)
    if particles.weight_mult is not None:
        q_vec = q_vec * particles.weight_mult
    if particles.charge_state is not None:
        q_vec = q_vec * np.maximum(particles.charge_state, 1).astype(np.float64)
    return q_vec


def _species_charge_for_push(species: Species2D, particles: ParticleArrays) -> float | np.ndarray:
    if particles.charge_state is None:
        return float(species.charge_c)
    return float(species.charge_c) * np.maximum(particles.charge_state, 1).astype(np.float64)


def _concat_particles(rank_particles: Sequence[ParticleArrays]) -> ParticleArrays:
    non_empty = [rp for rp in rank_particles if rp.count > 0]
    if not non_empty:
        return ParticleArrays.empty()
    any_q = any(rp.charge_state is not None for rp in non_empty)
    any_w = any(rp.weight_mult is not None for rp in non_empty)
    q_arr = (
        np.concatenate(
            [np.ones(rp.count, dtype=np.int32) if rp.charge_state is None else rp.charge_state for rp in non_empty]
        )
        if any_q
        else None
    )
    w_arr = (
        np.concatenate(
            [np.ones(rp.count, dtype=np.float64) if rp.weight_mult is None else rp.weight_mult for rp in non_empty]
        )
        if any_w
        else None
    )
    return ParticleArrays(
        np.concatenate([rp.r_m for rp in non_empty]),
        np.concatenate([rp.z_m for rp in non_empty]),
        np.concatenate([rp.vr_m_per_s for rp in non_empty]),
        np.concatenate([rp.vt_m_per_s for rp in non_empty]),
        np.concatenate([rp.vz_m_per_s for rp in non_empty]),
        charge_state=q_arr,
        weight_mult=w_arr,
    )


@dataclass(frozen=True, slots=True)
class Azimuthal3DStepResult:
    """Per-step field, energy, spoke-mode, and domain-decomposition telemetry bundle."""

    step: int
    time_s: float
    phi_v: np.ndarray
    e_r_v_per_m: np.ndarray
    e_theta_v_per_m: np.ndarray
    e_z_v_per_m: np.ndarray
    mode_energies_j: np.ndarray
    mode_l2_power: np.ndarray
    electron_count: int
    ion_count: int
    kinetic_energy_e_j: float
    kinetic_energy_i_j: float
    total_kinetic_energy_j: float
    field_energy_j: float
    migrated_electrons: int
    migrated_ions: int
    rebalanced: bool
    load_imbalance: float
    z_splits: tuple[int, ...]
    max_mode_residual_l2: float
    absorbed_electrons: dict[str, int]
    absorbed_ions: dict[str, int]


class Azimuthal3DMultiRankRunner:
    """Self-contained multi-step 3D3V electrostatic PIC driver with axial domain decomposition.

    Combines:
    * :class:`AzimuthalPoisson3D` decoupled Helmholtz solves for ``m = 0 .. max_mode``;
    * :class:`AxialDomainDecomposition` ``num_ranks`` axial slabs with halo folding,
      ghost-cell field synchronization, cross-rank particle migration, and periodic
      histogram-based dynamic load balancing;
    * full 3D3V relativistic Boris push with axis-regular cylindrical position advance
      and periodic ``theta`` wraparound;
    * live Parseval-exact azimuthal spoke mode energy spectrum diagnostics.
    """

    def __init__(
        self,
        masks: MeshMasks,
        *,
        azimuthal_config: AzimuthalModeConfig | None = None,
        decomp_config: DomainDecompConfig | None = None,
        potentials: BoundaryPotentials | None = None,
        boundary_phi_3d: np.ndarray | None = None,
        dirichlet_mask: np.ndarray | None = None,
        b_r_t: np.ndarray | None = None,
        b_theta_t: np.ndarray | None = None,
        b_z_t: np.ndarray | None = None,
        dt_s: float = 2.0e-12,
        macro_weight: float = 1.0e5,
        ion_subcycle: int = 1,
        fixed_point: bool = True,
        boundary_mode: Literal["absorbing", "reflecting"] = "absorbing",
        dynamic_load_balance: bool = True,
        min_slab_cells: int = 1,
        cell_work_floor: float = 0.0,
        communicator: CommunicatorBackend | None = None,
        z_splits: Sequence[int] | None = None,
        poisson_relative_tolerance: float = 1.0e-11,
    ) -> None:
        if not isinstance(masks, MeshMasks):
            raise PIC2DValidationError(f"masks must be a MeshMasks, got {type(masks).__name__}")
        if potentials is not None and boundary_phi_3d is not None:
            raise PIC2DValidationError("specify at most one of potentials or boundary_phi_3d")
        if boundary_mode not in ("absorbing", "reflecting"):
            raise PIC2DValidationError("boundary_mode must be 'absorbing' or 'reflecting'")
        if isinstance(ion_subcycle, (bool, np.bool_)) or not isinstance(ion_subcycle, (int, np.integer)) or int(ion_subcycle) < 1:
            raise PIC2DValidationError("ion_subcycle must be a positive integer")
        if isinstance(min_slab_cells, (bool, np.bool_)) or not isinstance(min_slab_cells, (int, np.integer)) or int(min_slab_cells) < 1:
            raise PIC2DValidationError("min_slab_cells must be a positive integer")

        self.masks = masks
        self.grid = masks.grid
        self.azimuthal_config = (
            AzimuthalModeConfig(enabled=True) if azimuthal_config is None else azimuthal_config
        )
        self.decomp_config = DomainDecompConfig() if decomp_config is None else decomp_config
        self.dt_s = _positive_real("dt_s", dt_s)
        self.macro_weight = _positive_real("macro_weight", macro_weight)
        self.ion_subcycle = int(ion_subcycle)
        self.fixed_point = bool(fixed_point)
        self.boundary_mode = boundary_mode
        self.dynamic_load_balance = bool(dynamic_load_balance)
        self.min_slab_cells = int(min_slab_cells)
        self.cell_work_floor = float(cell_work_floor)

        self.potentials: BoundaryPotentials | None = (
            BoundaryPotentials(0.0, 0.0) if (potentials is None and boundary_phi_3d is None) else potentials
        )
        self.boundary_phi_3d: np.ndarray | None = (
            None if boundary_phi_3d is None else np.asarray(boundary_phi_3d, dtype=np.float64).copy()
        )

        self.poisson = AzimuthalPoisson3D(
            masks,
            self.azimuthal_config,
            dirichlet_mask=dirichlet_mask,
            relative_tolerance=poisson_relative_tolerance,
        )
        comm = (
            LocalInMemoryCommunicator(self.decomp_config.num_ranks)
            if communicator is None
            else communicator
        )
        self.decomp = AxialDomainDecomposition(
            self.grid,
            self.decomp_config,
            z_splits=z_splits,
            communicator=comm,
        )

        self.electron = electron_species(self.macro_weight)
        self.ion = xenon_ion_species(self.macro_weight)

        shape = self.grid.node_shape
        self.b_r_global = np.zeros(shape, dtype=np.float64) if b_r_t is None else _validate_node_array("b_r_t", b_r_t, shape)
        self.b_theta_global = np.zeros(shape, dtype=np.float64) if b_theta_t is None else _validate_node_array("b_theta_t", b_theta_t, shape)
        self.b_z_global = np.zeros(shape, dtype=np.float64) if b_z_t is None else _validate_node_array("b_z_t", b_z_t, shape)
        self._scatter_magnetic_fields()

        p = self.decomp.num_ranks
        self.rank_electrons: list[ParticleArrays] = [ParticleArrays.empty() for _ in range(p)]
        self.rank_e_theta: list[np.ndarray] = [np.zeros(0, dtype=np.float64) for _ in range(p)]
        self.rank_ions: list[ParticleArrays] = [ParticleArrays.empty() for _ in range(p)]
        self.rank_i_theta: list[np.ndarray] = [np.zeros(0, dtype=np.float64) for _ in range(p)]

        self.step_count: int = 0
        self.time_s: float = 0.0
        self.last_result: Azimuthal3DStepResult | None = None

    @property
    def num_ranks(self) -> int:
        return self.decomp.num_ranks

    @property
    def communicator(self) -> CommunicatorBackend:
        return self.decomp.communicator

    def _scatter_magnetic_fields(self) -> None:
        self._b_r_local = self._distribute_and_exchange_field(self.b_r_global)
        self._b_t_local = self._distribute_and_exchange_field(self.b_theta_global)
        self._b_z_local = self._distribute_and_exchange_field(self.b_z_global)

    def set_magnetic_field(
        self,
        b_r_t: np.ndarray,
        b_z_t: np.ndarray,
        b_theta_t: np.ndarray | None = None,
    ) -> None:
        """Update the 2D axisymmetric magnetic field (e.g. from ``DarwinEMCoupler``) and sync halos."""

        shape = self.grid.node_shape
        self.b_r_global = _validate_node_array("b_r_t", b_r_t, shape)
        self.b_z_global = _validate_node_array("b_z_t", b_z_t, shape)
        self.b_theta_global = (
            np.zeros(shape, dtype=np.float64)
            if b_theta_t is None
            else _validate_node_array("b_theta_t", b_theta_t, shape)
        )
        self._scatter_magnetic_fields()

    def _distribute_and_exchange_field(self, global_field: np.ndarray) -> list[np.ndarray]:
        """Populate each rank's canonical interior slice and synchronize halos via ``exchange_field_halos``."""

        nr_nodes = self.grid.radial_cells + 1
        trailing = global_field.shape[2:]
        local_buffers: list[np.ndarray] = []
        for slab in self.decomp.slabs:
            buf = np.zeros((nr_nodes, slab.local_node_count, *trailing), dtype=np.float64)
            buf[:, slab.canonical_local_slice, ...] = global_field[:, slab.global_canonical_slice, ...]
            local_buffers.append(buf)
        return self.decomp.exchange_field_halos(local_buffers)

    def load_particles(
        self,
        electrons: ParticleArrays,
        electron_theta_rad: np.ndarray,
        ions: ParticleArrays,
        ion_theta_rad: np.ndarray,
    ) -> None:
        """Validate, wrap ``theta``, and partition global 3D3V electrons and ions onto ranks."""

        span = self.azimuthal_config.theta_span_rad
        e_th = _wrap_theta(electron_theta_rad, span)
        i_th = _wrap_theta(ion_theta_rad, span)
        if e_th.ndim != 1 or e_th.shape[0] != electrons.count:
            raise PIC2DValidationError("electron_theta_rad must be 1-D matching electrons.count")
        if i_th.ndim != 1 or i_th.shape[0] != ions.count:
            raise PIC2DValidationError("ion_theta_rad must be 1-D matching ions.count")
        if not (np.isfinite(e_th).all() and np.isfinite(i_th).all()):
            raise PIC2DValidationError("particle azimuthal coordinates must be finite")

        e_parts, e_extra = self.decomp.partition_particles(electrons, extra_fields={"theta_rad": e_th})
        i_parts, i_extra = self.decomp.partition_particles(ions, extra_fields={"theta_rad": i_th})
        assert e_extra is not None and i_extra is not None
        self.rank_electrons = e_parts
        self.rank_e_theta = [ex["theta_rad"] for ex in e_extra]
        self.rank_ions = i_parts
        self.rank_i_theta = [ex["theta_rad"] for ex in i_extra]

    def gather_global_particles(
        self,
    ) -> tuple[ParticleArrays, np.ndarray, ParticleArrays, np.ndarray]:
        """Reassemble global ``(electrons, e_theta, ions, i_theta)`` across all ranks."""

        e_all = _concat_particles(self.rank_electrons)
        i_all = _concat_particles(self.rank_ions)
        e_th = (
            np.concatenate([th for th in self.rank_e_theta if th.size > 0])
            if e_all.count > 0
            else np.zeros(0, dtype=np.float64)
        )
        i_th = (
            np.concatenate([th for th in self.rank_i_theta if th.size > 0])
            if i_all.count > 0
            else np.zeros(0, dtype=np.float64)
        )
        return e_all, e_th, i_all, i_th

    def _apply_reflecting_boundaries(
        self,
        r_new: np.ndarray,
        z_new: np.ndarray,
        vr_new: np.ndarray,
        vz_new: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        geom = self.grid.geometry
        z_lo = geom.z_min_m
        z_hi = geom.domain_z_max_m
        eps_z = 1.0e-12 * self.grid.dz_m
        eps_r = 1.0e-12 * self.grid.dr_m

        r_out = r_new.copy()
        z_out = z_new.copy()
        vr_out = vr_new.copy()
        vz_out = vz_new.copy()

        lo_z = z_out < z_lo
        if np.any(lo_z):
            z_out[lo_z] = np.clip(2.0 * z_lo - z_out[lo_z], z_lo + eps_z, z_hi - eps_z)
            vz_out[lo_z] = np.abs(vz_out[lo_z])

        hi_z = z_out >= z_hi
        if np.any(hi_z):
            z_out[hi_z] = np.clip(2.0 * z_hi - z_out[hi_z], z_lo + eps_z, z_hi - eps_z)
            vz_out[hi_z] = -np.abs(vz_out[hi_z])

        # Evaluate local channel/plume wall radius at each particle's z coordinate.
        r_wall = np.array(
            [
                geom.max_radius_m if (geom.has_plume and float(zv) >= geom.z_max_m) else geom.wall_radius_m(float(zv))
                for zv in z_out
            ],
            dtype=np.float64,
        )
        hi_r = r_out >= r_wall
        if np.any(hi_r):
            r_out[hi_r] = np.clip(2.0 * r_wall[hi_r] - r_out[hi_r], 0.0, np.maximum(r_wall[hi_r] - eps_r, 0.0))
            vr_out[hi_r] = -np.abs(vr_out[hi_r])

        return r_out, z_out, vr_out, vz_out

    def _push_species_on_rank(
        self,
        rank: int,
        species: Species2D,
        particles: ParticleArrays,
        theta_rad: np.ndarray,
        e_r_loc: np.ndarray,
        e_t_loc: np.ndarray,
        e_z_loc: np.ndarray,
        species_dt: float,
    ) -> tuple[ParticleArrays, np.ndarray, tuple[int, int, int]]:
        if particles.count == 0:
            return particles, theta_rad, (0, 0, 0)

        slab = self.decomp.slab(rank)
        er, et, ez = _gather_local_field_3d(
            self.grid,
            slab,
            e_r_loc,
            e_t_loc,
            e_z_loc,
            particles.r_m,
            particles.z_m,
            theta_rad,
            sector_fraction=self.azimuthal_config.sector_fraction,
        )
        br = _gather_local_field_2d(self.grid, slab, self._b_r_local[rank], particles.r_m, particles.z_m)
        bt = _gather_local_field_2d(self.grid, slab, self._b_t_local[rank], particles.r_m, particles.z_m)
        bz = _gather_local_field_2d(self.grid, slab, self._b_z_local[rank], particles.r_m, particles.z_m)

        q_push = _species_charge_for_push(species, particles)
        vr_p, vt_p, vz_p = boris_push_3d(
            particles.vr_m_per_s,
            particles.vt_m_per_s,
            particles.vz_m_per_s,
            er,
            et,
            ez,
            br,
            bt,
            bz,
            q_push,
            species.mass_kg,
            species_dt,
        )
        r_new, z_new, theta_new, vr_new, vt_new, vz_new = advance_positions_3d(
            particles.r_m,
            particles.z_m,
            theta_rad,
            vr_p,
            vt_p,
            vz_p,
            species_dt,
            self.azimuthal_config.theta_span_rad,
        )

        if self.boundary_mode == "reflecting":
            r_new, z_new, vr_new, vz_new = self._apply_reflecting_boundaries(r_new, z_new, vr_new, vz_new)
            moved = ParticleArrays(
                r_new,
                z_new,
                vr_new,
                vt_new,
                vz_new,
                charge_state=particles.charge_state,
                weight_mult=particles.weight_mult,
            )
            return moved, theta_new, (0, 0, 0)

        codes = kernels.classify_boundary(self.masks, r_new, z_new)
        if np.any(codes == kernels.BOUNDARY_INVALID):
            raise PIC2DStabilityError(
                f"rank {rank}: 3D particle crossed more than one cell in a single step (Courant violation)"
            )
        n_anode = int(np.count_nonzero(codes == kernels.BOUNDARY_ANODE))
        n_exit = int(np.count_nonzero(codes == kernels.BOUNDARY_EXIT))
        n_wall = int(np.count_nonzero(codes == kernels.BOUNDARY_WALL))
        keep = codes == kernels.BOUNDARY_INSIDE
        moved = ParticleArrays(
            r_new,
            z_new,
            vr_new,
            vt_new,
            vz_new,
            charge_state=particles.charge_state,
            weight_mult=particles.weight_mult,
        )
        return moved.select(keep), theta_new[keep].copy(), (n_anode, n_exit, n_wall)

    def _maybe_rebalance(self, next_step: int) -> tuple[bool, int, int]:
        if (
            not self.dynamic_load_balance
            or self.num_ranks <= 1
            or next_step % self.decomp_config.balance_interval_steps != 0
        ):
            return False, 0, 0

        hist_e = self.decomp.axial_particle_histogram(self.rank_electrons)
        hist_i = self.decomp.axial_particle_histogram(self.rank_ions)
        hist_total = hist_e + hist_i
        target_splits = compute_balanced_splits(
            hist_total,
            self.num_ranks,
            min_cells=self.min_slab_cells,
            cell_work_floor=self.cell_work_floor,
        )
        if target_splits == self.decomp.z_splits:
            return False, 0, 0

        self.decomp.update_splits(target_splits)
        self._scatter_magnetic_fields()
        mig_e = self.decomp.migrate_particles(
            self.rank_electrons,
            extra_fields=[{"theta_rad": th} for th in self.rank_e_theta],
        )
        mig_i = self.decomp.migrate_particles(
            self.rank_ions,
            extra_fields=[{"theta_rad": th} for th in self.rank_i_theta],
        )
        assert mig_e.extra_fields is not None and mig_i.extra_fields is not None
        self.rank_electrons = mig_e.rank_particles
        self.rank_e_theta = [ex["theta_rad"] for ex in mig_e.extra_fields]
        self.rank_ions = mig_i.rank_particles
        self.rank_i_theta = [ex["theta_rad"] for ex in mig_i.extra_fields]
        return True, mig_e.migrated_count, mig_i.migrated_count

    def step(self) -> Azimuthal3DStepResult:
        """Execute one complete 3D3V multi-rank electrostatic PIC cycle."""

        p = self.num_ranks
        n_theta = self.azimuthal_config.n_theta
        sector = self.azimuthal_config.sector_fraction
        ion_step = (self.step_count + 1) % self.ion_subcycle == 0

        # 1. Per-rank 3D trilinear charge deposition onto local slab+halo buffers
        q_e_local: list[np.ndarray] = []
        q_i_local: list[np.ndarray] = []
        for r in range(p):
            q_e_local.append(
                self.decomp.deposit_local_charge_3d(
                    r,
                    self.rank_electrons[r].r_m,
                    self.rank_electrons[r].z_m,
                    self.rank_e_theta[r],
                    _species_particle_charge(self.electron, self.rank_electrons[r]),
                    n_theta=n_theta,
                    sector_fraction=sector,
                    fixed_point=self.fixed_point,
                )
            )
            q_i_local.append(
                self.decomp.deposit_local_charge_3d(
                    r,
                    self.rank_ions[r].r_m,
                    self.rank_ions[r].z_m,
                    self.rank_i_theta[r],
                    _species_particle_charge(self.ion, self.rank_ions[r]),
                    n_theta=n_theta,
                    sector_fraction=sector,
                    fixed_point=self.fixed_point,
                )
            )

        # 2. Additive charge-halo folding (exact species-wise folding avoids split-plane cancellation)
        q_e_folded = self.decomp.fold_charge_halos(q_e_local)
        q_i_folded = self.decomp.fold_charge_halos(q_i_local)
        q_net_global = self.decomp.assemble_global_field(q_e_folded) + self.decomp.assemble_global_field(q_i_folded)

        # 3. Decoupled azimuthal Fourier-mode 3D cylindrical Poisson solve (m = 0 .. active_max_mode)
        poisson_res = self.poisson.solve_deposited_charge(
            q_net_global,
            potentials=self.potentials,
            boundary_phi_3d=self.boundary_phi_3d,
        )

        # 4. Canonical field distribution + ghost-cell halo exchange across all ranks
        e_r_local = self._distribute_and_exchange_field(poisson_res.e_r_v_per_m)
        e_t_local = self._distribute_and_exchange_field(poisson_res.e_theta_v_per_m)
        e_z_local = self._distribute_and_exchange_field(poisson_res.e_z_v_per_m)

        # 5. Per-rank 3D gather + 3D3V Boris push + periodic theta wrap + boundary classification
        abs_e_local: list[np.ndarray] = []
        abs_i_local: list[np.ndarray] = []
        pushed_e: list[ParticleArrays] = []
        pushed_e_th: list[np.ndarray] = []
        pushed_i: list[ParticleArrays] = []
        pushed_i_th: list[np.ndarray] = []

        for r in range(p):
            e_new, e_th_new, abs_e = self._push_species_on_rank(
                r,
                self.electron,
                self.rank_electrons[r],
                self.rank_e_theta[r],
                e_r_local[r],
                e_t_local[r],
                e_z_local[r],
                self.dt_s,
            )
            pushed_e.append(e_new)
            pushed_e_th.append(e_th_new)
            abs_e_local.append(np.array(abs_e, dtype=np.int64))

            if ion_step:
                i_new, i_th_new, abs_i = self._push_species_on_rank(
                    r,
                    self.ion,
                    self.rank_ions[r],
                    self.rank_i_theta[r],
                    e_r_local[r],
                    e_t_local[r],
                    e_z_local[r],
                    self.dt_s * self.ion_subcycle,
                )
                pushed_i.append(i_new)
                pushed_i_th.append(i_th_new)
                abs_i_local.append(np.array(abs_i, dtype=np.int64))
            else:
                pushed_i.append(self.rank_ions[r])
                pushed_i_th.append(self.rank_i_theta[r])
                abs_i_local.append(np.zeros(3, dtype=np.int64))

        # 6. Cross-rank particle migration (preserving theta_rad losslessly)
        mig_e = self.decomp.migrate_particles(
            pushed_e,
            extra_fields=[{"theta_rad": th} for th in pushed_e_th],
        )
        assert mig_e.extra_fields is not None
        self.rank_electrons = mig_e.rank_particles
        self.rank_e_theta = [ex["theta_rad"] for ex in mig_e.extra_fields]
        migrated_e = mig_e.migrated_count

        if ion_step:
            mig_i = self.decomp.migrate_particles(
                pushed_i,
                extra_fields=[{"theta_rad": th} for th in pushed_i_th],
            )
            assert mig_i.extra_fields is not None
            self.rank_ions = mig_i.rank_particles
            self.rank_i_theta = [ex["theta_rad"] for ex in mig_i.extra_fields]
            migrated_i = mig_i.migrated_count
        else:
            migrated_i = 0

        # 7. Periodic dynamic load balancing
        next_step = self.step_count + 1
        rebalanced, reb_mig_e, reb_mig_i = self._maybe_rebalance(next_step)
        migrated_e += reb_mig_e
        migrated_i += reb_mig_i

        # 8. Global reductions & azimuthal spoke mode energy spectrum
        abs_e_tot = self.communicator.allreduce_sum(abs_e_local)
        abs_i_tot = self.communicator.allreduce_sum(abs_i_local)

        e_counts = self.communicator.allgather_scalars([float(rp.count) for rp in self.rank_electrons])
        i_counts = self.communicator.allgather_scalars([float(rp.count) for rp in self.rank_ions])
        rank_loads = e_counts + i_counts
        imb = load_imbalance(rank_loads)

        ke_e_ranks = [
            np.array([kernels.kinetic_energy_j(self.electron, rp)], dtype=np.float64)
            for rp in self.rank_electrons
        ]
        ke_i_ranks = [
            np.array([kernels.kinetic_energy_j(self.ion, rp)], dtype=np.float64)
            for rp in self.rank_ions
        ]
        ke_e_j = float(self.communicator.allreduce_sum(ke_e_ranks)[0])
        ke_i_j = float(self.communicator.allreduce_sum(ke_i_ranks)[0])

        mode_l2 = azimuthal_mode_energies(
            poisson_res.phi_v,
            max_mode=self.poisson.active_max_mode,
        )

        self.step_count = next_step
        self.time_s = self.step_count * self.dt_s

        result = Azimuthal3DStepResult(
            step=self.step_count,
            time_s=self.time_s,
            phi_v=poisson_res.phi_v,
            e_r_v_per_m=poisson_res.e_r_v_per_m,
            e_theta_v_per_m=poisson_res.e_theta_v_per_m,
            e_z_v_per_m=poisson_res.e_z_v_per_m,
            mode_energies_j=poisson_res.mode_energies_j,
            mode_l2_power=mode_l2,
            electron_count=int(round(float(np.sum(e_counts)))),
            ion_count=int(round(float(np.sum(i_counts)))),
            kinetic_energy_e_j=ke_e_j,
            kinetic_energy_i_j=ke_i_j,
            total_kinetic_energy_j=ke_e_j + ke_i_j,
            field_energy_j=float(np.sum(poisson_res.mode_energies_j)),
            migrated_electrons=int(migrated_e),
            migrated_ions=int(migrated_i),
            rebalanced=rebalanced,
            load_imbalance=imb,
            z_splits=self.decomp.z_splits,
            max_mode_residual_l2=poisson_res.max_mode_residual_l2,
            absorbed_electrons={
                "anode": int(abs_e_tot[0]),
                "exit": int(abs_e_tot[1]),
                "wall": int(abs_e_tot[2]),
            },
            absorbed_ions={
                "anode": int(abs_i_tot[0]),
                "exit": int(abs_i_tot[1]),
                "wall": int(abs_i_tot[2]),
            },
        )
        self.last_result = result
        return result

    def run(self, steps: int) -> list[Azimuthal3DStepResult]:
        """Advance ``steps`` 3D3V multi-rank PIC cycles and return per-step results."""

        if isinstance(steps, (bool, np.bool_)) or not isinstance(steps, (int, np.integer)) or int(steps) < 0:
            raise PIC2DValidationError("steps must be a non-negative integer")
        return [self.step() for _ in range(int(steps))]

    def telemetry_dict(self, result: Azimuthal3DStepResult | None = None) -> dict[str, float]:
        """Format live 3D azimuthal spoke spectrum and multi-rank telemetry for JSONL."""

        res = self.last_result if result is None else result
        if res is None:
            return {
                "azimuthal_dominant_spoke_mode": 0.0,
                "azimuthal_spoke_energy_fraction": 0.0,
                "azimuthal_max_e_theta_v_m": 0.0,
                "decomp_num_ranks": float(self.num_ranks),
                "decomp_load_imbalance": 0.0,
                "decomp_migrated_particles": 0.0,
            }
        w_modes = res.mode_energies_j
        w_tot = float(np.sum(w_modes))
        if w_modes.size > 1:
            spoke_slice = w_modes[1:]
            dom_spoke = int(np.argmax(spoke_slice)) + 1 if float(np.max(spoke_slice)) > 0.0 else 0
            spoke_frac = float(np.sum(spoke_slice) / w_tot) if w_tot > 0.0 else 0.0
        else:
            dom_spoke = 0
            spoke_frac = 0.0

        row: dict[str, float] = {
            "azimuthal_dominant_spoke_mode": float(dom_spoke),
            "azimuthal_spoke_energy_fraction": spoke_frac,
            "azimuthal_max_e_theta_v_m": float(np.max(np.abs(res.e_theta_v_per_m))) if res.e_theta_v_per_m.size else 0.0,
            "decomp_num_ranks": float(self.num_ranks),
            "decomp_load_imbalance": float(res.load_imbalance),
            "decomp_migrated_particles": float(res.migrated_electrons + res.migrated_ions),
        }
        for m in range(w_modes.size):
            row[f"azimuthal_mode_{m}_energy_uj"] = float(w_modes[m] * 1.0e6)
        if isinstance(self.communicator, LocalInMemoryCommunicator):
            row["decomp_comm_bytes_transferred"] = float(self.communicator.bytes_transferred)
        return row

    def export_state(self) -> dict[str, Any]:
        """Export global 3D3V particle state and decomposition metadata for checkpointing."""

        e_all, e_th, i_all, i_th = self.gather_global_particles()
        return {
            "step_count": int(self.step_count),
            "time_s": float(self.time_s),
            "z_splits": list(self.decomp.z_splits),
            "electrons": e_all.copy(),
            "electron_theta_rad": e_th.copy(),
            "ions": i_all.copy(),
            "ion_theta_rad": i_th.copy(),
            "azimuthal_config": self.azimuthal_config.to_dict(),
            "decomp_config": self.decomp_config.to_dict(),
        }

    def load_state(self, payload: Mapping[str, Any]) -> None:
        """Restore global 3D3V particle state and split planes from :meth:`export_state`."""

        if not isinstance(payload, Mapping):
            raise PIC2DValidationError(f"load_state expects a mapping, got {type(payload).__name__}")
        if "z_splits" in payload:
            self.decomp.update_splits(payload["z_splits"])
            self._scatter_magnetic_fields()
        self.load_particles(
            payload["electrons"],
            payload["electron_theta_rad"],
            payload["ions"],
            payload["ion_theta_rad"],
        )
        self.step_count = int(payload.get("step_count", 0))
        self.time_s = float(payload.get("time_s", self.step_count * self.dt_s))


__all__ = [
    "Azimuthal3DMultiRankRunner",
    "Azimuthal3DStepResult",
    "DarwinEMCoupler",
    "advance_positions_3d",
    "boris_push_3d",
]
