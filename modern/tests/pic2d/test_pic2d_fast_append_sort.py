"""Unit and physics tests for direct atomic-append spawn/SEE and periodic cell-sorting.

Verifies:
* ``atomic_spawn_from_flags_kernel`` + ``atomic_spawn_commit_kernel`` on ``warp-cpu``
  matches legacy ``array_scan`` + ``spawn_kernel`` + ``spawn_commit_kernel`` in exact
  birth counts, particle multiset, total charge, fixed-point ``acc_i`` (bitwise),
  ionization map ``d_ion``, total kinetic energy, total momentum, flag clearing,
  out-of-range flag safety, and fail-closed capacity overflow;
* ``launch_see_atomic_append`` matches legacy ``warp_see.launch_see_stage`` on
  ``warp-cpu`` for both electron-induced (Vaughan + Sydorenko) and ion-induced SEE
  in exact emitted counts, particle multiset, bitwise ``acc_wall`` surface charge,
  tallies, per-column diagnostics, flag clearing, and capacity overflow;
* ``sort_particles_by_cell_cpu`` and Warp ``sort_species_by_cell`` preserve the exact
  particle multiset, total mass/charge/momentum/KE, multi-charge-state ions, and
  strictly monotonically order cell keys ``i * nz + j`` (bitwise match between CPU
  and Warp CPU), while compacting dead slots and preserving device pointers;
* opt-in ``WarpBackend(..., fast_atomic_append=True, particle_sort_interval=K)`` keeps
  ``PIC2DConfig`` / ``config_sha256`` untouched, validates arguments, runs full
  PIC-MCC + SEE steps with exact particle/charge/energy conservation, and produces
  cell-sorted particle arrays after sort steps;
* a ``@pytest.mark.skipif(...)`` CUDA parity test compares
  ``WarpBackend(..., fast_atomic_append=True, particle_sort_interval=10)`` vs default
  ``WarpBackend`` on a full PIC-MCC + SEE step sequence.
"""

from __future__ import annotations

import numpy as np
import pytest

from cft_revival.pic2d import artifacts
from cft_revival.pic2d.fields import linear_psi_field_map, uniform_field_map
from cft_revival.pic2d.kernels import FIXED_POINT_SCALE
from cft_revival.pic2d.mcc import MCCConfig, XenonCrossSections
from cft_revival.pic2d.mesh import build_mesh_masks
from cft_revival.pic2d.models import (
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    LIGHT_SPEED_M_PER_S,
    XENON_MASS_KG,
    BoundaryPotentials,
    ChannelGeometry,
    Grid2D,
    ParticleArrays,
    PIC2DValidationError,
    PoissonConfig2D,
    StabilityLimits,
)
from cft_revival.pic2d.see import SEEConfig
from cft_revival.pic2d.simulation import (
    InjectionConfig,
    PIC2DConfig,
    SeedPlasmaConfig,
    Simulation,
)
from cft_revival.pic2d.warp_fast_append import (
    compute_cell_keys_cpu,
    sort_particles_by_cell_cpu,
)

wp = pytest.importorskip("warp")

from cft_revival.pic2d.warp_backend import (
    STATS_OVERFLOW,
    STATS_SEE_BACKSCATTERED,
    STATS_SEE_CLAMPED,
    STATS_SEE_EMITTED,
    STATS_SEE_IMPACTS,
    STATS_SEE_ION_EMITTED,
    STATS_SEE_KE,
    STATS_SEE_PZ,
    STATS_SEE_YIELD_SUM,
    STATS_SIZE,
    DeviceSpecies,
    WarpBackend,
    device_available,
    resolve_device,
    spawn_commit_kernel,
    spawn_kernel,
)
from cft_revival.pic2d.warp_fast_append import (
    atomic_append_births_kernel,
    atomic_spawn_commit_kernel,
    atomic_spawn_from_flags_kernel,
    launch_see_atomic_append,
    sort_species_by_cell,
)
from cft_revival.pic2d.warp_see import launch_see_stage

STRAIGHT_GEOMETRY = ChannelGeometry(2.0e-3, 0.0, 8.0e-3, 8.0e-3, 2.0e-3)


def _relativistic_ke_j(
    vr: np.ndarray,
    vt: np.ndarray,
    vz: np.ndarray,
    mass_kg: float,
    weight: float,
) -> float:
    c2 = LIGHT_SPEED_M_PER_S * LIGHT_SPEED_M_PER_S
    v2 = vr * vr + vt * vt + vz * vz
    gm1 = (v2 / c2) / (1.0 + np.sqrt(1.0 - v2 / c2))
    return float(np.sum(gm1 * mass_kg * weight * c2))


def _canonical_particle_rows(
    r: np.ndarray,
    z: np.ndarray,
    vr: np.ndarray,
    vt: np.ndarray,
    vz: np.ndarray,
    charge_state: np.ndarray | None = None,
) -> np.ndarray:
    cols = [r, z, vr, vt, vz]
    if charge_state is not None:
        cols.append(charge_state.astype(np.float64))
    if len(r) == 0:
        return np.zeros((0, len(cols)), dtype=np.float64)
    mat = np.column_stack(cols)
    order = np.lexsort([mat[:, c] for c in range(mat.shape[1] - 1, -1, -1)])
    return mat[order]


def _make_device_species(
    capacity: int,
    n_used: int,
    r: np.ndarray,
    z: np.ndarray,
    vr: np.ndarray,
    vt: np.ndarray,
    vz: np.ndarray,
    alive: np.ndarray,
    charge_state: np.ndarray | None = None,
    device: str = "cpu",
) -> DeviceSpecies:
    dev = resolve_device(device)
    buf_r = np.zeros(capacity, dtype=np.float64)
    buf_z = np.zeros(capacity, dtype=np.float64)
    buf_vr = np.zeros(capacity, dtype=np.float64)
    buf_vt = np.zeros(capacity, dtype=np.float64)
    buf_vz = np.zeros(capacity, dtype=np.float64)
    buf_alive = np.zeros(capacity, dtype=np.int32)
    buf_q = np.ones(capacity, dtype=np.int32)
    m = len(r)
    if m:
        buf_r[:m] = r
        buf_z[:m] = z
        buf_vr[:m] = vr
        buf_vt[:m] = vt
        buf_vz[:m] = vz
        buf_alive[:m] = alive
        if charge_state is not None:
            buf_q[:m] = charge_state
    return DeviceSpecies(
        capacity=capacity,
        bound=n_used,
        alive=int(np.sum(buf_alive[:n_used] != 0)),
        r=wp.array(buf_r, dtype=wp.float64, device=dev),
        z=wp.array(buf_z, dtype=wp.float64, device=dev),
        vr=wp.array(buf_vr, dtype=wp.float64, device=dev),
        vt=wp.array(buf_vt, dtype=wp.float64, device=dev),
        vz=wp.array(buf_vz, dtype=wp.float64, device=dev),
        alive_flags=wp.array(buf_alive, dtype=wp.int32, device=dev),
        charge_state=wp.array(buf_q, dtype=wp.int32, device=dev),
        weight_mult=wp.ones(capacity, dtype=wp.float64, device=dev),
    )


def _pic_mcc_see_config(
    *,
    see: SEEConfig | None = None,
    seed: int = 17,
    device_sync_steps: int = 10,
    poisson_method: str = "direct",
) -> PIC2DConfig:
    grid = Grid2D(STRAIGHT_GEOMETRY, radial_cells=10, axial_cells=32)
    return PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=250.0, exit_v=0.0),
        dt_s=5.0e-12,
        macro_weight=2.0e6,
        seed=seed,
        injection=InjectionConfig(0.05, 2.0),
        seed_plasma=SeedPlasmaConfig(1.5e16, 12.0),
        mcc=MCCConfig(neutral_density_per_m3=2.0e21),
        poisson=PoissonConfig2D(method=poisson_method),  # type: ignore[arg-type]
        reference_density_per_m3=1.5e16,
        reference_electron_temperature_ev=12.0,
        limits=StabilityLimits(max_cell_debye_ratio=5.0),
        series_interval_steps=device_sync_steps,
        device_sync_steps=device_sync_steps,
        ion_subcycle=5,
        see=see,
    )


# ---------------------------------------------------------------------------
# 1. Atomic-append ionization spawn tests (CPU reference & Warp CPU)
# ---------------------------------------------------------------------------


def test_atomic_spawn_matches_legacy_scan_and_cpu_reference_on_warp_cpu() -> None:
    """Atomic-append spawn matches legacy scan spawn in counts, charge, KE, momentum, and acc_i."""

    assert atomic_append_births_kernel is atomic_spawn_from_flags_kernel
    dev = resolve_device("cpu")
    grid = Grid2D(STRAIGHT_GEOMETRY, radial_cells=8, axial_cells=24)
    nr, nz = grid.cell_shape
    node_count = int(np.prod(grid.node_shape))
    rng = np.random.default_rng(12345)

    n_e0 = 64
    n_i0 = 40
    e_cap = 160
    i_cap = 128
    e_dim = 100  # larger than n_e0 to exercise fixed-shape tail guards

    r0 = rng.uniform(0.0, STRAIGHT_GEOMETRY.bore_radius_m * 0.99, size=n_e0)
    z0 = rng.uniform(STRAIGHT_GEOMETRY.z_min_m, STRAIGHT_GEOMETRY.z_max_m * 0.99, size=n_e0)
    vr0 = rng.normal(0.0, 1.0e6, size=n_e0)
    vt0 = rng.normal(0.0, 1.0e6, size=n_e0)
    vz0 = rng.normal(0.0, 1.0e6, size=n_e0)
    alive_e0 = np.ones(n_e0, dtype=np.int32)
    alive_e0[::9] = 0  # include dead holes

    ir0 = rng.uniform(0.0, STRAIGHT_GEOMETRY.bore_radius_m * 0.99, size=n_i0)
    iz0 = rng.uniform(STRAIGHT_GEOMETRY.z_min_m, STRAIGHT_GEOMETRY.z_max_m * 0.99, size=n_i0)
    ivr0 = rng.normal(0.0, 1.0e3, size=n_i0)
    ivt0 = rng.normal(0.0, 1.0e3, size=n_i0)
    ivz0 = rng.normal(0.0, 1.0e3, size=n_i0)
    alive_i0 = np.ones(n_i0, dtype=np.int32)
    q_i0 = rng.choice(np.array([1, 2], dtype=np.int32), size=n_i0)

    # Mark 17 ionizing parents among live slots < n_e0, plus 3 stray flags >= n_e0
    ionize_np = np.zeros(e_cap, dtype=np.int32)
    live_slots = np.flatnonzero(alive_e0 != 0)
    chosen = rng.choice(live_slots, size=17, replace=False)
    ionize_np[chosen] = 1
    ionize_np[n_e0 + 2] = 1
    ionize_np[n_e0 + 5] = 1
    ionize_np[e_dim - 1] = 1

    sec_vr = rng.normal(0.0, 1.5e6, size=e_cap)
    sec_vt = rng.normal(0.0, 1.5e6, size=e_cap)
    sec_vz = rng.normal(0.0, 1.5e6, size=e_cap)
    ion_vr = rng.normal(0.0, 4.0e2, size=e_cap)
    ion_vt = rng.normal(0.0, 4.0e2, size=e_cap)
    ion_vz = rng.normal(0.0, 4.0e2, size=e_cap)

    # --- Run atomic-append path ---
    e_atom = _make_device_species(e_cap, n_e0, r0, z0, vr0, vt0, vz0, alive_e0)
    i_atom = _make_device_species(i_cap, n_i0, ir0, iz0, ivr0, ivt0, ivz0, alive_i0, q_i0)
    slots_atom = wp.array(np.array([n_e0, n_i0], dtype=np.int32), dtype=wp.int32, device=dev)
    ionize_atom = wp.array(ionize_np.copy(), dtype=wp.int32, device=dev)
    birth_counter = wp.zeros(1, dtype=wp.int32, device=dev)
    stats_atom = wp.zeros(STATS_SIZE, dtype=wp.float64, device=dev)
    acc_i_atom = wp.zeros(node_count, dtype=wp.int64, device=dev)
    d_ion_atom = wp.zeros(node_count, dtype=wp.float64, device=dev)

    sec_wp = [wp.array(a, dtype=wp.float64, device=dev) for a in (sec_vr, sec_vt, sec_vz)]
    ionv_wp = [wp.array(a, dtype=wp.float64, device=dev) for a in (ion_vr, ion_vt, ion_vz)]

    wp.launch(
        atomic_spawn_from_flags_kernel,
        dim=e_dim,
        inputs=[
            ionize_atom,
            slots_atom,
            birth_counter,
            e_dim,
            e_cap,
            i_cap,
            e_atom.r,
            e_atom.z,
            sec_wp[0],
            sec_wp[1],
            sec_wp[2],
            ionv_wp[0],
            ionv_wp[1],
            ionv_wp[2],
            e_atom.r,
            e_atom.z,
            e_atom.vr,
            e_atom.vt,
            e_atom.vz,
            e_atom.alive_flags,
            e_atom.charge_state,
            i_atom.r,
            i_atom.z,
            i_atom.vr,
            i_atom.vt,
            i_atom.vz,
            i_atom.alive_flags,
            i_atom.charge_state,
            e_atom.weight_mult,
            i_atom.weight_mult,
            0,
            stats_atom,
            STATS_OVERFLOW,
            grid.dr_m,
            grid.dz_m,
            STRAIGHT_GEOMETRY.z_min_m,
            nr,
            nz,
            FIXED_POINT_SCALE,
            acc_i_atom,
            1,
            d_ion_atom,
        ],
        device=dev,
    )
    wp.launch(
        atomic_spawn_commit_kernel,
        dim=1,
        inputs=[birth_counter, slots_atom, e_cap, i_cap],
        device=dev,
    )

    # --- Run legacy array_scan + spawn_kernel + spawn_commit_kernel path ---
    # Zero stray flags >= n_e0 for legacy scan (legacy assumes mcc_kernel zeroed them)
    ionize_leg_np = ionize_np.copy()
    ionize_leg_np[n_e0:] = 0
    e_leg = _make_device_species(e_cap, n_e0, r0, z0, vr0, vt0, vz0, alive_e0)
    i_leg = _make_device_species(i_cap, n_i0, ir0, iz0, ivr0, ivt0, ivz0, alive_i0, q_i0)
    slots_leg = wp.array(np.array([n_e0, n_i0], dtype=np.int32), dtype=wp.int32, device=dev)
    ionize_leg = wp.array(ionize_leg_np, dtype=wp.int32, device=dev)
    offsets_leg = wp.zeros(e_cap, dtype=wp.int32, device=dev)
    stats_leg = wp.zeros(STATS_SIZE, dtype=wp.float64, device=dev)
    acc_i_leg = wp.zeros(node_count, dtype=wp.int64, device=dev)
    d_ion_leg = wp.zeros(node_count, dtype=wp.float64, device=dev)

    wp.utils.array_scan(ionize_leg[:e_dim], offsets_leg[:e_dim], inclusive=False)
    wp.launch(
        spawn_kernel,
        dim=e_dim,
        inputs=[
            ionize_leg,
            offsets_leg,
            slots_leg,
            e_cap,
            i_cap,
            e_leg.r,
            e_leg.z,
            sec_wp[0],
            sec_wp[1],
            sec_wp[2],
            ionv_wp[0],
            ionv_wp[1],
            ionv_wp[2],
            e_leg.r,
            e_leg.z,
            e_leg.vr,
            e_leg.vt,
            e_leg.vz,
            e_leg.alive_flags,
            e_leg.charge_state,
            i_leg.r,
            i_leg.z,
            i_leg.vr,
            i_leg.vt,
            i_leg.vz,
            i_leg.alive_flags,
            i_leg.charge_state,
            stats_leg,
            STATS_OVERFLOW,
            grid.dr_m,
            grid.dz_m,
            STRAIGHT_GEOMETRY.z_min_m,
            nr,
            nz,
            FIXED_POINT_SCALE,
            acc_i_leg,
            1,
            d_ion_leg,
            e_leg.weight_mult,
            i_leg.weight_mult,
            0,
        ],
        device=dev,
    )
    wp.launch(
        spawn_commit_kernel,
        dim=1,
        inputs=[ionize_leg, offsets_leg, slots_leg, e_cap, i_cap],
        device=dev,
    )

    # Exact birth counts, cleared flags, zeroed counter, no overflow
    assert slots_atom.numpy().tolist() == [n_e0 + 17, n_i0 + 17]
    assert slots_atom.numpy().tolist() == slots_leg.numpy().tolist()
    assert int(birth_counter.numpy()[0]) == 0
    assert float(stats_atom.numpy()[STATS_OVERFLOW]) == 0.0
    assert np.all(ionize_atom.numpy()[:n_e0] == 0)

    # Bit-identical fixed-point ion charge deposit and ionization map
    assert np.array_equal(acc_i_atom.numpy(), acc_i_leg.numpy())
    assert np.allclose(d_ion_atom.numpy(), d_ion_leg.numpy(), rtol=0.0, atol=1e-14)
    assert float(np.sum(d_ion_atom.numpy())) == pytest.approx(17.0, rel=1e-14)
    assert float(np.sum(acc_i_atom.numpy())) / FIXED_POINT_SCALE == pytest.approx(17.0, rel=1e-12)

    # Exact born particle multiset, total charge, KE, and momentum
    ne_end = n_e0 + 17
    ni_end = n_i0 + 17
    e_born_atom = _canonical_particle_rows(
        e_atom.r.numpy()[n_e0:ne_end],
        e_atom.z.numpy()[n_e0:ne_end],
        e_atom.vr.numpy()[n_e0:ne_end],
        e_atom.vt.numpy()[n_e0:ne_end],
        e_atom.vz.numpy()[n_e0:ne_end],
        e_atom.charge_state.numpy()[n_e0:ne_end],
    )
    e_born_ref = _canonical_particle_rows(
        r0[chosen],
        z0[chosen],
        sec_vr[chosen],
        sec_vt[chosen],
        sec_vz[chosen],
        np.ones(17, dtype=np.int32),
    )
    assert np.array_equal(e_born_atom, e_born_ref)
    assert np.all(e_atom.alive_flags.numpy()[n_e0:ne_end] == 1)

    i_born_atom = _canonical_particle_rows(
        i_atom.r.numpy()[n_i0:ni_end],
        i_atom.z.numpy()[n_i0:ni_end],
        i_atom.vr.numpy()[n_i0:ni_end],
        i_atom.vt.numpy()[n_i0:ni_end],
        i_atom.vz.numpy()[n_i0:ni_end],
        i_atom.charge_state.numpy()[n_i0:ni_end],
    )
    i_born_ref = _canonical_particle_rows(
        r0[chosen],
        z0[chosen],
        ion_vr[chosen],
        ion_vt[chosen],
        ion_vz[chosen],
        np.ones(17, dtype=np.int32),
    )
    assert np.array_equal(i_born_atom, i_born_ref)
    assert np.all(i_atom.alive_flags.numpy()[n_i0:ni_end] == 1)

    weight = 2.0e6
    ke_e_atom = _relativistic_ke_j(
        e_atom.vr.numpy()[n_e0:ne_end],
        e_atom.vt.numpy()[n_e0:ne_end],
        e_atom.vz.numpy()[n_e0:ne_end],
        ELECTRON_MASS_KG,
        weight,
    )
    ke_e_ref = _relativistic_ke_j(sec_vr[chosen], sec_vt[chosen], sec_vz[chosen], ELECTRON_MASS_KG, weight)
    assert ke_e_atom == pytest.approx(ke_e_ref, rel=1e-14)

    ke_i_atom = _relativistic_ke_j(
        i_atom.vr.numpy()[n_i0:ni_end],
        i_atom.vt.numpy()[n_i0:ni_end],
        i_atom.vz.numpy()[n_i0:ni_end],
        XENON_MASS_KG,
        weight,
    )
    ke_i_ref = _relativistic_ke_j(ion_vr[chosen], ion_vt[chosen], ion_vz[chosen], XENON_MASS_KG, weight)
    assert ke_i_atom == pytest.approx(ke_i_ref, rel=1e-14)

    pz_atom = ELECTRON_MASS_KG * weight * float(np.sum(e_atom.vz.numpy()[n_e0:ne_end])) + (
        XENON_MASS_KG * weight * float(np.sum(i_atom.vz.numpy()[n_i0:ni_end]))
    )
    pz_ref = ELECTRON_MASS_KG * weight * float(np.sum(sec_vz[chosen])) + (
        XENON_MASS_KG * weight * float(np.sum(ion_vz[chosen]))
    )
    assert pz_atom == pytest.approx(pz_ref, rel=1e-14)


@pytest.mark.parametrize("overflow_species", ["electrons", "ions"])
def test_atomic_spawn_capacity_overflow_fails_closed(overflow_species: str) -> None:
    """Exceeding electron or ion capacity flags STATS_OVERFLOW and clamps slots safely."""

    dev = resolve_device("cpu")
    grid = Grid2D(STRAIGHT_GEOMETRY, radial_cells=6, axial_cells=12)
    nr, nz = grid.cell_shape
    node_count = int(np.prod(grid.node_shape))

    n_e0 = 16
    n_i0 = 16
    e_cap = 20 if overflow_species == "electrons" else 40
    i_cap = 20 if overflow_species == "ions" else 40
    n_births = 7  # exceeds remaining room (4) for the tight species

    r0 = np.full(n_e0, 5.0e-4)
    z0 = np.full(n_e0, 3.0e-3)
    zeros = np.zeros(n_e0)
    alive = np.ones(n_e0, dtype=np.int32)

    e_sp = _make_device_species(e_cap, n_e0, r0, z0, zeros, zeros, zeros, alive)
    i_sp = _make_device_species(i_cap, n_i0, r0, z0, zeros, zeros, zeros, alive)
    slots = wp.array(np.array([n_e0, n_i0], dtype=np.int32), dtype=wp.int32, device=dev)

    ionize_np = np.zeros(e_cap, dtype=np.int32)
    ionize_np[:n_births] = 1
    ionize = wp.array(ionize_np, dtype=wp.int32, device=dev)
    birth_counter = wp.zeros(1, dtype=wp.int32, device=dev)
    stats = wp.zeros(STATS_SIZE, dtype=wp.float64, device=dev)
    acc_i = wp.zeros(node_count, dtype=wp.int64, device=dev)
    d_ion = wp.zeros(node_count, dtype=wp.float64, device=dev)
    z_cap = wp.zeros(e_cap, dtype=wp.float64, device=dev)

    wp.launch(
        atomic_spawn_from_flags_kernel,
        dim=e_cap,
        inputs=[
            ionize,
            slots,
            birth_counter,
            e_cap,
            e_cap,
            i_cap,
            e_sp.r,
            e_sp.z,
            z_cap,
            z_cap,
            z_cap,
            z_cap,
            z_cap,
            z_cap,
            e_sp.r,
            e_sp.z,
            e_sp.vr,
            e_sp.vt,
            e_sp.vz,
            e_sp.alive_flags,
            e_sp.charge_state,
            i_sp.r,
            i_sp.z,
            i_sp.vr,
            i_sp.vt,
            i_sp.vz,
            i_sp.alive_flags,
            i_sp.charge_state,
            e_sp.weight_mult,
            i_sp.weight_mult,
            0,
            stats,
            STATS_OVERFLOW,
            grid.dr_m,
            grid.dz_m,
            STRAIGHT_GEOMETRY.z_min_m,
            nr,
            nz,
            FIXED_POINT_SCALE,
            acc_i,
            0,
            d_ion,
        ],
        device=dev,
    )
    wp.launch(
        atomic_spawn_commit_kernel,
        dim=1,
        inputs=[birth_counter, slots, e_cap, i_cap],
        device=dev,
    )

    assert float(stats.numpy()[STATS_OVERFLOW]) == float(n_births - 4)
    assert int(slots.numpy()[0]) <= e_cap
    assert int(slots.numpy()[1]) <= i_cap
    assert int(birth_counter.numpy()[0]) == 0
    assert np.all(ionize.numpy() == 0)
    # Only the 4 births that fit were deposited
    assert float(np.sum(acc_i.numpy())) / FIXED_POINT_SCALE == pytest.approx(4.0, rel=1e-12)


# ---------------------------------------------------------------------------
# 2. Direct atomic-append SEE emission parity test on Warp CPU
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_ion", [False, True])
def test_see_atomic_append_matches_legacy_see_stage_on_warp_cpu(is_ion: bool) -> None:
    """Fused atomic-append SEE matches legacy scan SEE in counts, multiset, wall charge, and tallies."""

    see_cfg = SEEConfig(material="BN", ion_induced_yield=0.5)
    cfg = _pic_mcc_see_config(see=see_cfg, seed=29, device_sync_steps=5)
    masks = build_mesh_masks(cfg.grid)
    field = uniform_field_map(cfg.grid, b_z_t=0.02)
    xs = XenonCrossSections.synthetic_for_tests()

    be_legacy = WarpBackend(cfg, masks, field, xs, device="cpu", use_graph=False, step_graph=False)
    be_fast = WarpBackend(
        cfg,
        masks,
        field,
        xs,
        device="cpu",
        use_graph=False,
        step_graph=False,
        fast_atomic_append=True,
    )

    # Seed particles right next to the outer radial wall moving outward so wall hits trigger SEE
    rng = np.random.default_rng(77)
    n_part = 48
    dr = cfg.grid.dr_m
    r_near = np.full(n_part, STRAIGHT_GEOMETRY.bore_radius_m - 0.1 * dr)
    z_pos = rng.uniform(STRAIGHT_GEOMETRY.z_min_m + 0.5 * cfg.grid.dz_m, STRAIGHT_GEOMETRY.z_max_m - 0.5 * cfg.grid.dz_m, size=n_part)
    speed = 5.0e4 if is_ion else 6.0e6
    vr = np.full(n_part, speed)
    vt = rng.normal(0.0, 0.2 * speed, size=n_part)
    vz = rng.normal(0.0, 0.2 * speed, size=n_part)
    particles = ParticleArrays(r_near, z_pos, vr, vt, vz)

    sim_ref = Simulation(cfg, field, cross_sections=xs, backend="cpu")
    st0 = sim_ref.export_state()
    if is_ion:
        st0.ions = particles.copy()
        st0.electrons = ParticleArrays(
            np.full(12, 5.0e-4),
            np.linspace(1e-3, 6e-3, 12),
            np.zeros(12),
            np.zeros(12),
            np.zeros(12),
        )
    else:
        st0.electrons = particles.copy()
        st0.ions = ParticleArrays.empty()

    be_legacy.load_state(st0)
    be_fast.load_state(st0)

    # Flag every second slot as a wall hit on both backends
    hit_flags = np.zeros(be_legacy.scratch_capacity, dtype=np.int32)
    hit_flags[:n_part:2] = 1
    for be in (be_legacy, be_fast):
        target_hit = be.see_hit_i if is_ion else be.see_hit_e
        wp.copy(target_hit, wp.array(hit_flags, dtype=wp.int32, device=be.device))

    sp_dt = cfg.dt_s * cfg.ion_subcycle if is_ion else cfg.dt_s
    slot = 1 if is_ion else 0
    launch_see_stage(
        be_legacy,
        be_legacy.species["i" if is_ion else "e"],
        slot,
        n_part,
        is_ion=is_ion,
        accumulate=True,
        species_dt=sp_dt,
    )
    launch_see_atomic_append(
        be_fast,
        be_fast.species["i" if is_ion else "e"],
        slot,
        n_part,
        is_ion=is_ion,
        accumulate=True,
        species_dt=sp_dt,
    )

    # Verify cleared hit flags and reset counter
    fast_hit = be_fast.see_hit_i if is_ion else be_fast.see_hit_e
    assert np.all(fast_hit.numpy()[:n_part] == 0)
    assert int(be_fast._fast_append.see_counter.numpy()[0]) == 0

    # Verify exact slot counts, bitwise acc_wall, per-column maps, and all SEE tallies
    assert np.array_equal(be_fast.slots.numpy(), be_legacy.slots.numpy())
    assert np.array_equal(be_fast.acc_wall.numpy(), be_legacy.acc_wall.numpy())
    assert np.allclose(be_fast.d_see_e.numpy(), be_legacy.d_see_e.numpy(), rtol=0.0, atol=1e-14)
    assert np.allclose(be_fast.d_see_energy.numpy(), be_legacy.d_see_energy.numpy(), rtol=1e-13, atol=1e-25)

    st_leg = be_legacy.stats.numpy()
    st_fast = be_fast.stats.numpy()
    emitted_slot = STATS_SEE_ION_EMITTED if is_ion else STATS_SEE_EMITTED
    assert st_fast[emitted_slot] > 0.0
    for idx in (
        STATS_SEE_IMPACTS,
        STATS_SEE_EMITTED,
        STATS_SEE_ION_EMITTED,
        STATS_SEE_BACKSCATTERED,
        STATS_SEE_CLAMPED,
        STATS_OVERFLOW,
    ):
        assert st_fast[idx] == st_leg[idx]
    for idx in (STATS_SEE_YIELD_SUM, STATS_SEE_KE, STATS_SEE_PZ):
        assert st_fast[idx] == pytest.approx(st_leg[idx], rel=1e-13, abs=1e-25)

    # Verify exact emitted electron multiset
    n0 = st0.electrons.count
    n_end = int(be_fast.slots.numpy()[0])
    assert n_end > n0
    fast_rows = _canonical_particle_rows(
        be_fast.species["e"].r.numpy()[n0:n_end],
        be_fast.species["e"].z.numpy()[n0:n_end],
        be_fast.species["e"].vr.numpy()[n0:n_end],
        be_fast.species["e"].vt.numpy()[n0:n_end],
        be_fast.species["e"].vz.numpy()[n0:n_end],
        be_fast.species["e"].charge_state.numpy()[n0:n_end],
    )
    leg_rows = _canonical_particle_rows(
        be_legacy.species["e"].r.numpy()[n0:n_end],
        be_legacy.species["e"].z.numpy()[n0:n_end],
        be_legacy.species["e"].vr.numpy()[n0:n_end],
        be_legacy.species["e"].vt.numpy()[n0:n_end],
        be_legacy.species["e"].vz.numpy()[n0:n_end],
        be_legacy.species["e"].charge_state.numpy()[n0:n_end],
    )
    assert np.allclose(fast_rows, leg_rows, rtol=1e-14, atol=0.0)


def test_see_atomic_append_capacity_overflow_fails_closed() -> None:
    """SEE atomic-append flags STATS_OVERFLOW and clamps slots[0] when electron capacity is full."""

    see_cfg = SEEConfig(yield_model="constant", constant_yield=2.0, max_emitted_per_impact=4)
    cfg = _pic_mcc_see_config(see=see_cfg, seed=13, device_sync_steps=5)
    masks = build_mesh_masks(cfg.grid)
    field = uniform_field_map(cfg.grid, b_z_t=0.02)
    xs = XenonCrossSections.synthetic_for_tests()

    be = WarpBackend(
        cfg,
        masks,
        field,
        xs,
        device="cpu",
        use_graph=False,
        step_graph=False,
        fast_atomic_append=True,
    )
    n_part = 16
    dr = cfg.grid.dr_m
    r_near = np.full(n_part, STRAIGHT_GEOMETRY.bore_radius_m - 0.1 * dr)
    z_pos = np.linspace(STRAIGHT_GEOMETRY.z_min_m + cfg.grid.dz_m, STRAIGHT_GEOMETRY.z_max_m - cfg.grid.dz_m, n_part)
    vr = np.full(n_part, 5.0e6)
    zeros = np.zeros(n_part)
    sim_ref = Simulation(cfg, field, cross_sections=xs, backend="cpu")
    st0 = sim_ref.export_state()
    st0.electrons = ParticleArrays(r_near, z_pos, vr, zeros, zeros)
    st0.ions = ParticleArrays.empty()
    be.load_state(st0)

    # Tighten electron capacity to allow only 5 emitted electrons while 10 hits x 2 = 20 attempt to emit
    tight_cap = n_part + 5
    be.species["e"] = _make_device_species(
        tight_cap, n_part, r_near, z_pos, vr, zeros, zeros, np.ones(n_part, dtype=np.int32)
    )
    be._set_slots(n_part, 0)
    hit_flags = np.zeros(be.scratch_capacity, dtype=np.int32)
    hit_flags[:10] = 1
    wp.copy(be.see_hit_e, wp.array(hit_flags, dtype=wp.int32, device=be.device))

    launch_see_atomic_append(
        be,
        be.species["e"],
        0,
        n_part,
        is_ion=False,
        accumulate=False,
        species_dt=cfg.dt_s,
    )

    assert float(be.stats.numpy()[STATS_OVERFLOW]) == 15.0
    assert int(be.slots.numpy()[0]) == tight_cap
    assert int(be._fast_append.see_counter.numpy()[0]) == 0
    assert np.all(be.see_hit_e.numpy()[:n_part] == 0)


# ---------------------------------------------------------------------------
# 3. CPU & Warp CPU Cell-Sorting tests
# ---------------------------------------------------------------------------


def test_sort_particles_by_cell_cpu_preserves_invariants_and_monotonic_keys() -> None:
    """CPU cell-sorting compacts dead slots, preserves multiset/conservation, and orders i*nz+j."""

    grid = Grid2D(STRAIGHT_GEOMETRY, radial_cells=10, axial_cells=25)
    nr, nz = grid.cell_shape
    rng = np.random.default_rng(2026)

    n = 300
    r = rng.uniform(0.0, STRAIGHT_GEOMETRY.bore_radius_m, size=n)
    z = rng.uniform(STRAIGHT_GEOMETRY.z_min_m, STRAIGHT_GEOMETRY.z_max_m, size=n)
    # Include exact boundary edge coordinates to verify clamping
    r[0], z[0] = 0.0, STRAIGHT_GEOMETRY.z_min_m
    r[1], z[1] = STRAIGHT_GEOMETRY.bore_radius_m * 1.05, STRAIGHT_GEOMETRY.z_max_m * 1.05
    vr = rng.normal(0.0, 2.0e6, size=n)
    vt = rng.normal(0.0, 2.0e6, size=n)
    vz = rng.normal(5.0e5, 2.0e6, size=n)
    charge_state = rng.choice(np.array([1, 2, 3], dtype=np.int32), size=n)
    alive = rng.choice(np.array([0, 1, 1, 1], dtype=np.int32), size=n)
    alive[0] = 1
    alive[1] = 1

    particles = ParticleArrays(r, z, vr, vt, vz, charge_state=charge_state)
    sorted_p = sort_particles_by_cell_cpu(
        particles,
        grid.dr_m,
        grid.dz_m,
        STRAIGHT_GEOMETRY.z_min_m,
        nr,
        nz,
        alive=alive,
    )

    live_mask = alive != 0
    expected_n = int(np.sum(live_mask))
    assert sorted_p.count == expected_n
    assert sorted_p.charge_state is not None

    # Strictly monotonically non-decreasing cell keys i * nz + j
    keys = compute_cell_keys_cpu(
        sorted_p.r_m,
        sorted_p.z_m,
        grid.dr_m,
        grid.dz_m,
        STRAIGHT_GEOMETRY.z_min_m,
        nr,
        nz,
    )
    assert np.all(keys >= 0) and np.all(keys < nr * nz)
    assert np.all(np.diff(keys) >= 0)

    # Exact multiset preservation
    got_rows = _canonical_particle_rows(
        sorted_p.r_m,
        sorted_p.z_m,
        sorted_p.vr_m_per_s,
        sorted_p.vt_m_per_s,
        sorted_p.vz_m_per_s,
        sorted_p.charge_state,
    )
    ref_rows = _canonical_particle_rows(
        r[live_mask],
        z[live_mask],
        vr[live_mask],
        vt[live_mask],
        vz[live_mask],
        charge_state[live_mask],
    )
    assert np.array_equal(got_rows, ref_rows)

    # Conservation of total mass, charge, momentum, and kinetic energy
    weight = 1.0e6
    assert int(np.sum(sorted_p.charge_state)) == int(np.sum(charge_state[live_mask]))
    assert float(np.sum(sorted_p.charge_state) * ELEMENTARY_CHARGE_C * weight) == pytest.approx(
        float(np.sum(charge_state[live_mask]) * ELEMENTARY_CHARGE_C * weight), rel=1e-15
    )
    for comp, orig in (
        (sorted_p.vr_m_per_s, vr[live_mask]),
        (sorted_p.vt_m_per_s, vt[live_mask]),
        (sorted_p.vz_m_per_s, vz[live_mask]),
    ):
        assert float(np.sum(comp)) == pytest.approx(float(np.sum(orig)), rel=1e-13)
    ke_sorted = _relativistic_ke_j(
        sorted_p.vr_m_per_s, sorted_p.vt_m_per_s, sorted_p.vz_m_per_s, XENON_MASS_KG, weight
    )
    ke_orig = _relativistic_ke_j(vr[live_mask], vt[live_mask], vz[live_mask], XENON_MASS_KG, weight)
    assert ke_sorted == pytest.approx(ke_orig, rel=1e-14)

    # Edge cases: all dead & empty
    all_dead = sort_particles_by_cell_cpu(
        particles,
        grid.dr_m,
        grid.dz_m,
        STRAIGHT_GEOMETRY.z_min_m,
        nr,
        nz,
        alive=np.zeros(n, dtype=np.int32),
    )
    assert all_dead.count == 0 and all_dead.charge_state is not None
    empty = sort_particles_by_cell_cpu(
        ParticleArrays.empty(),
        grid.dr_m,
        grid.dz_m,
        STRAIGHT_GEOMETRY.z_min_m,
        nr,
        nz,
    )
    assert empty.count == 0 and empty.charge_state is None


def test_sort_species_by_cell_warp_cpu_matches_cpu_reference_bitwise() -> None:
    """Warp CPU cell-sort matches CPU reference bitwise, updates slots, and preserves pointers."""

    dev = resolve_device("cpu")
    grid = Grid2D(STRAIGHT_GEOMETRY, radial_cells=12, axial_cells=20)
    nr, nz = grid.cell_shape
    rng = np.random.default_rng(9001)

    capacity = 512
    used = 320
    r = rng.uniform(0.0, STRAIGHT_GEOMETRY.bore_radius_m, size=used)
    z = rng.uniform(STRAIGHT_GEOMETRY.z_min_m, STRAIGHT_GEOMETRY.z_max_m, size=used)
    vr = rng.normal(0.0, 1.0e6, size=used)
    vt = rng.normal(0.0, 1.0e6, size=used)
    vz = rng.normal(0.0, 1.0e6, size=used)
    alive = rng.choice(np.array([0, 1, 1], dtype=np.int32), size=used)
    charge_state = rng.choice(np.array([1, 2, 3], dtype=np.int32), size=used)

    sp = _make_device_species(capacity, used, r, z, vr, vt, vz, alive, charge_state)
    # Plant stale nonzero alive flags beyond ``used`` to ensure ``p < slots[slot]`` guard works
    stale = sp.alive_flags.numpy().copy()
    stale[used + 5] = 1
    wp.copy(sp.alive_flags, wp.array(stale, dtype=wp.int32, device=dev))

    ptrs_before = (sp.r.ptr, sp.z.ptr, sp.vr.ptr, sp.vt.ptr, sp.vz.ptr, sp.alive_flags.ptr, sp.charge_state.ptr)
    slots = wp.array(np.array([used, 0], dtype=np.int32), dtype=wp.int32, device=dev)

    sort_species_by_cell(
        sp,
        slots,
        0,
        capacity,
        dr_m=grid.dr_m,
        dz_m=grid.dz_m,
        z_min_m=STRAIGHT_GEOMETRY.z_min_m,
        nr=nr,
        nz=nz,
        device=dev,
    )

    # Pointers unchanged (CUDA-graph safety)
    ptrs_after = (sp.r.ptr, sp.z.ptr, sp.vr.ptr, sp.vt.ptr, sp.vz.ptr, sp.alive_flags.ptr, sp.charge_state.ptr)
    assert ptrs_after == ptrs_before

    ref = sort_particles_by_cell_cpu(
        ParticleArrays(r, z, vr, vt, vz, charge_state=charge_state),
        grid.dr_m,
        grid.dz_m,
        STRAIGHT_GEOMETRY.z_min_m,
        nr,
        nz,
        alive=alive,
    )
    n_alive = ref.count
    assert int(slots.numpy()[0]) == n_alive
    assert np.all(sp.alive_flags.numpy()[:n_alive] == 1)
    assert np.all(sp.alive_flags.numpy()[n_alive:capacity] == 0)

    assert np.array_equal(sp.r.numpy()[:n_alive], ref.r_m)
    assert np.array_equal(sp.z.numpy()[:n_alive], ref.z_m)
    assert np.array_equal(sp.vr.numpy()[:n_alive], ref.vr_m_per_s)
    assert np.array_equal(sp.vt.numpy()[:n_alive], ref.vt_m_per_s)
    assert np.array_equal(sp.vz.numpy()[:n_alive], ref.vz_m_per_s)
    assert np.array_equal(sp.charge_state.numpy()[:n_alive], ref.charge_state)

    # Cell keys strictly non-decreasing
    keys = compute_cell_keys_cpu(
        sp.r.numpy()[:n_alive],
        sp.z.numpy()[:n_alive],
        grid.dr_m,
        grid.dz_m,
        STRAIGHT_GEOMETRY.z_min_m,
        nr,
        nz,
    )
    assert np.all(np.diff(keys) >= 0)

    # All-dead / zero-slot edge case
    slots_zero = wp.array(np.array([0, 0], dtype=np.int32), dtype=wp.int32, device=dev)
    sort_species_by_cell(
        sp,
        slots_zero,
        0,
        capacity,
        dr_m=grid.dr_m,
        dz_m=grid.dz_m,
        z_min_m=STRAIGHT_GEOMETRY.z_min_m,
        nr=nr,
        nz=nz,
        device=dev,
    )
    assert int(slots_zero.numpy()[0]) == 0
    assert np.all(sp.alive_flags.numpy()[:capacity] == 0)


# ---------------------------------------------------------------------------
# 4. Full WarpBackend PIC-MCC + SEE integration tests on Warp CPU
# ---------------------------------------------------------------------------


def test_warp_backend_opt_in_flags_validation_and_config_identity_unchanged() -> None:
    """Opt-in flags validate cleanly and never alter PIC2DConfig or config_sha256."""

    cfg = _pic_mcc_see_config(see=SEEConfig(material="BN"), seed=5, device_sync_steps=5)
    id_before = artifacts.config_identity(cfg)
    masks = build_mesh_masks(cfg.grid)
    field = linear_psi_field_map(cfg.grid, 12.0)
    xs = XenonCrossSections.synthetic_for_tests()

    be_default = WarpBackend(cfg, masks, field, xs, device="cpu", use_graph=False, step_graph=False)
    assert be_default.fast_atomic_append is False
    assert be_default.particle_sort_interval == 0
    assert be_default._fast_append is None

    with pytest.raises(PIC2DValidationError):
        WarpBackend(cfg, masks, field, xs, device="cpu", fast_atomic_append=1)  # type: ignore[arg-type]
    with pytest.raises(PIC2DValidationError):
        WarpBackend(cfg, masks, field, xs, device="cpu", particle_sort_interval=-1)
    with pytest.raises(PIC2DValidationError):
        WarpBackend(cfg, masks, field, xs, device="cpu", particle_sort_interval=True)

    assert artifacts.config_identity(cfg) == id_before


def test_warp_cpu_pic_mcc_see_fast_append_and_periodic_sort_full_cycle() -> None:
    """Full PIC-MCC+SEE cycle on warp-cpu with fast_atomic_append and periodic cell-sorting."""

    see_cfg = SEEConfig(material="BN", ion_induced_yield=0.1)
    cfg = _pic_mcc_see_config(see=see_cfg, seed=31, device_sync_steps=10, poisson_method="direct")
    masks = build_mesh_masks(cfg.grid)
    field = linear_psi_field_map(cfg.grid, 10.0)
    xs = XenonCrossSections.synthetic_for_tests()

    sim_init = Simulation(cfg, field, cross_sections=xs, backend="cpu")
    initial_state = sim_init.export_state()

    # 1) Legacy default WarpBackend on CPU
    be_legacy = WarpBackend(cfg, masks, field, xs, device="cpu", use_graph=False, step_graph=False)
    be_legacy.load_state(initial_state)

    # 2) fast_atomic_append=True (no sorting) -> exact match with legacy on sequential warp-cpu
    be_fast = WarpBackend(
        cfg,
        masks,
        field,
        xs,
        device="cpu",
        use_graph=False,
        step_graph=False,
        fast_atomic_append=True,
        particle_sort_interval=0,
    )
    be_fast.load_state(initial_state)

    # 3) fast_atomic_append=True + particle_sort_interval=5 (sorts mid-sync at step 5,15 and at sync 10,20)
    be_sorted = WarpBackend(
        cfg,
        masks,
        field,
        xs,
        device="cpu",
        use_graph=False,
        step_graph=False,
        fast_atomic_append=True,
        particle_sort_interval=5,
    )
    be_sorted.load_state(initial_state)

    n_steps = 20
    for step_idx in range(n_steps):
        acc = step_idx >= 10
        be_legacy.step(accumulate=acc)
        be_fast.step(accumulate=acc)
        be_sorted.step(accumulate=acc)

    st_leg = be_legacy.export_state()
    st_fast = be_fast.export_state()
    st_sort = be_sorted.export_state()

    # Fast-append without sorting matches legacy on single-threaded warp-cpu
    assert st_fast.cumulative["ionizations"] > 0.0
    assert st_fast.cumulative["see_electrons"] > 0.0
    assert st_fast.electrons.count == st_leg.electrons.count
    assert st_fast.ions.count == st_leg.ions.count
    assert st_fast.cumulative["ionizations"] == st_leg.cumulative["ionizations"]
    assert st_fast.cumulative["see_electrons"] == st_leg.cumulative["see_electrons"]
    assert st_fast.cumulative["see_impacts"] == st_leg.cumulative["see_impacts"]
    assert np.allclose(st_fast.phi_v, st_leg.phi_v, rtol=1e-12, atol=1e-12)
    assert np.allclose(st_fast.surface_charge_c, st_leg.surface_charge_c, rtol=1e-12, atol=1e-22)

    # Sorted run executed periodic sorts (4 sort steps x 2 species = 8 launches)
    assert be_sorted._fast_append is not None
    assert be_sorted._fast_append.sort_launches == 8

    # After step 20 (a sort step), exported electrons and ions are strictly cell-sorted
    nr, nz = cfg.grid.cell_shape
    e_keys = compute_cell_keys_cpu(
        st_sort.electrons.r_m,
        st_sort.electrons.z_m,
        cfg.grid.dr_m,
        cfg.grid.dz_m,
        STRAIGHT_GEOMETRY.z_min_m,
        nr,
        nz,
    )
    i_keys = compute_cell_keys_cpu(
        st_sort.ions.r_m,
        st_sort.ions.z_m,
        cfg.grid.dr_m,
        cfg.grid.dz_m,
        STRAIGHT_GEOMETRY.z_min_m,
        nr,
        nz,
    )
    assert st_sort.electrons.count > 0 and st_sort.ions.count > 0
    assert np.all(np.diff(e_keys) >= 0)
    assert np.all(np.diff(i_keys) >= 0)

    # Exact particle-count conservation identity holds for sorted run
    c = st_sort.cumulative
    expected_e = (
        initial_state.electrons.count
        + c["ionizations"]
        + c["injected_electrons"]
        + c["see_electrons"]
        + c["see_ion_induced_electrons"]
        - (c["anode_electrons"] + c["exit_electrons"] + c["wall_electrons"])
    )
    expected_i = (
        initial_state.ions.count
        + c["ionizations"]
        - (c["anode_ions"] + c["exit_ions"] + c["wall_ions"])
    )
    assert st_sort.electrons.count == int(expected_e)
    assert st_sort.ions.count == int(expected_i)
    # Physical distribution stays closely aligned with legacy default run
    assert abs(st_sort.electrons.count - st_leg.electrons.count) / max(st_leg.electrons.count, 1) < 0.05
    assert abs(st_sort.ions.count - st_leg.ions.count) / max(st_leg.ions.count, 1) < 0.05


# ---------------------------------------------------------------------------
# 5. CUDA parity test (skipped unless CUDA is available; excluded via -k "not cuda")
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not device_available("cuda:0"), reason="CUDA device required")
def test_cuda_fast_atomic_append_and_periodic_sort_parity() -> None:
    """Compare WarpBackend(fast_atomic_append=True, particle_sort_interval=10) vs default on CUDA."""

    see_cfg = SEEConfig(material="BN", ion_induced_yield=0.05)
    cfg = _pic_mcc_see_config(
        see=see_cfg,
        seed=42,
        device_sync_steps=20,
        poisson_method="device-direct",
    )
    masks = build_mesh_masks(cfg.grid)
    field = linear_psi_field_map(cfg.grid, 12.0)
    xs = XenonCrossSections.synthetic_for_tests()

    sim_init = Simulation(cfg, field, cross_sections=xs, backend="cpu")
    initial_state = sim_init.export_state()

    be_default = WarpBackend(
        cfg,
        masks,
        field,
        xs,
        device="cuda:0",
        use_graph=True,
        step_graph=True,
    )
    be_fast = WarpBackend(
        cfg,
        masks,
        field,
        xs,
        device="cuda:0",
        use_graph=True,
        step_graph=True,
        fast_atomic_append=True,
        particle_sort_interval=10,
    )
    be_default.load_state(initial_state)
    be_fast.load_state(initial_state)

    n_steps = 40
    for step_idx in range(n_steps):
        acc = step_idx >= 20
        be_default.step(accumulate=acc)
        be_fast.step(accumulate=acc)

    st_def = be_default.export_state()
    st_fast = be_fast.export_state()

    # Step-graph capture stayed active with fast atomic append + periodic cell sort
    assert be_fast.step_graph_active is True

    # Particles at step 40 (a sort step) are strictly monotonically cell-sorted
    nr, nz = cfg.grid.cell_shape
    e_keys = compute_cell_keys_cpu(
        st_fast.electrons.r_m,
        st_fast.electrons.z_m,
        cfg.grid.dr_m,
        cfg.grid.dz_m,
        STRAIGHT_GEOMETRY.z_min_m,
        nr,
        nz,
    )
    i_keys = compute_cell_keys_cpu(
        st_fast.ions.r_m,
        st_fast.ions.z_m,
        cfg.grid.dr_m,
        cfg.grid.dz_m,
        STRAIGHT_GEOMETRY.z_min_m,
        nr,
        nz,
    )
    assert np.all(np.diff(e_keys) >= 0)
    assert np.all(np.diff(i_keys) >= 0)

    # Exact particle-count conservation and tight distributional agreement with default CUDA backend
    c = st_fast.cumulative
    expected_e = (
        initial_state.electrons.count
        + c["ionizations"]
        + c["injected_electrons"]
        + c["see_electrons"]
        + c["see_ion_induced_electrons"]
        - (c["anode_electrons"] + c["exit_electrons"] + c["wall_electrons"])
    )
    expected_i = (
        initial_state.ions.count
        + c["ionizations"]
        - (c["anode_ions"] + c["exit_ions"] + c["wall_ions"])
    )
    assert st_fast.electrons.count == int(expected_e)
    assert st_fast.ions.count == int(expected_i)
    assert abs(st_fast.electrons.count - st_def.electrons.count) / max(st_def.electrons.count, 1) < 0.05
    assert abs(st_fast.ions.count - st_def.ions.count) / max(st_def.ions.count, 1) < 0.05
    # Reordering particle slots changes per-slot RNG assignment in MCC/SEE, so compare
    # distributional RMS field agreement rather than pointwise wall-node shot noise.
    rel_l2 = float(np.linalg.norm(st_fast.phi_v - st_def.phi_v) / max(np.linalg.norm(st_def.phi_v), 1.0))
    assert rel_l2 < 0.05

    # Also verify exact deterministic parity (rtol=1e-10) for collisionless periodic sort on CUDA
    cfg_det = PIC2DConfig(
        grid=cfg.grid,
        potentials=cfg.potentials,
        dt_s=cfg.dt_s,
        macro_weight=cfg.macro_weight,
        seed=cfg.seed,
        seed_plasma=cfg.seed_plasma,
        poisson=cfg.poisson,
        limits=cfg.limits,
        reference_density_per_m3=cfg.reference_density_per_m3,
        reference_electron_temperature_ev=cfg.reference_electron_temperature_ev,
        series_interval_steps=20,
        runtime_stability_check_steps=20,
        device_sync_steps=20,
    )
    be_det_ref = WarpBackend(cfg_det, masks, field, None, device="cuda:0", use_graph=True, step_graph=True)
    be_det_srt = WarpBackend(
        cfg_det, masks, field, None, device="cuda:0", use_graph=True, step_graph=True,
        fast_atomic_append=True, particle_sort_interval=10,
    )
    be_det_ref.load_state(initial_state)
    be_det_srt.load_state(initial_state)
    for _ in range(20):
        be_det_ref.step(accumulate=False)
        be_det_srt.step(accumulate=False)
    np.testing.assert_allclose(be_det_srt.export_state().phi_v, be_det_ref.export_state().phi_v, rtol=1e-10, atol=1e-10)
