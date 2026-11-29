"""Exact-order int64 radix sort for the PIC2D v2.4.0 Coulomb stage (``coulomb_v1``).

Verifies that ``WarpCoulombStage(..., ordering_mode="radix")`` (default) matches the legacy
quadratic ``coulomb_rank_kernel`` path (``ordering_mode="rank"``) bitwise:
* exact ``sorted_slots``, ``cell_of_sorted``, and ``starts`` parity across empty species, dead holes,
  boundary positions, balanced cells, and concentrated hotspots (and matching numpy's stable cell-slot sort);
* particle arrays and slot indices are never moved or reordered;
* capacity growth, stale tail slots, zero-particle launches, and memory accounting;
* full multi-step Coulomb cycle bitwise particle-state and ledger replay parity between ``"radix"`` and
  ``"rank"``, plus physical/distributional agreement with the numpy CPU reference (``coulomb.py``);
* checkpoint save/resume parity (including cross-mode resume from ``"radix"`` to ``"rank"``);
* byte-for-byte unchanged ``CoulombConfig.to_dict()`` and ``config_sha256`` identity.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cft_revival.pic2d import artifacts
from cft_revival.pic2d.coulomb import COULOMB_KEYS, CoulombConfig
from cft_revival.pic2d.fields import linear_psi_field_map
from cft_revival.pic2d.mcc import MCCConfig, XenonCrossSections
from cft_revival.pic2d.mesh import build_mesh_masks
from cft_revival.pic2d.models import (
    ELECTRON_MASS_KG,
    EV_J,
    XENON_MASS_KG,
    BoundaryPotentials,
    ChannelGeometry,
    Grid2D,
    ParticleArrays,
    PIC2DValidationError,
    PoissonConfig2D,
    StabilityLimits,
    electron_species,
    xenon_ion_species,
)
from cft_revival.pic2d.sensitivity import AnomalousCollisionConfig
from cft_revival.pic2d.simulation import (
    InjectionConfig,
    PIC2DConfig,
    SeedPlasmaConfig,
    Simulation,
)

wp = pytest.importorskip("warp")

from cft_revival.pic2d.warp_backend import SEED_STREAMS, DeviceSpecies, resolve_device, stream_seed
from cft_revival.pic2d.warp_coulomb import WarpCoulombStage

CFT_GEOMETRY = ChannelGeometry(2.0e-3, 0.0, 24.0e-3, 18.0e-3, 3.0e-3)
STRAIGHT_GEOMETRY = ChannelGeometry(2.0e-3, 0.0, 8.0e-3, 8.0e-3, 2.0e-3)


def _discharge_config(
    grid: Grid2D,
    *,
    coulomb: CoulombConfig | None,
    series: int = 20,
    seed: int = 5,
    device_sync_steps: int = 20,
    **extra,
) -> PIC2DConfig:
    return PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(300.0, 0.0),
        dt_s=5e-12,
        macro_weight=2e6,
        seed=seed,
        injection=InjectionConfig(0.05, 2.0),
        seed_plasma=SeedPlasmaConfig(1e16, 5.0),
        mcc=MCCConfig(1e21),
        poisson=PoissonConfig2D(method="direct"),
        reference_density_per_m3=1e16,
        reference_electron_temperature_ev=5.0,
        limits=StabilityLimits(max_cell_debye_ratio=2.0),
        series_interval_steps=series,
        device_sync_steps=device_sync_steps,
        coulomb=coulomb,
        **extra,
    )


def _make_stage(
    grid: Grid2D,
    config: CoulombConfig,
    *,
    ordering_mode: str | None = None,
    weight: float = 1.0e6,
) -> WarpCoulombStage:
    wp.init()
    dev = resolve_device("cpu")
    masks = build_mesh_masks(grid)
    return WarpCoulombStage(
        config,
        grid,
        masks,
        weight,
        dev,
        electron=electron_species(weight),
        ion=xenon_ion_species(weight),
        seed_streams=SEED_STREAMS,
        ordering_mode=ordering_mode,  # type: ignore[arg-type]
    )


def _upload_with_holes(
    r: np.ndarray,
    z: np.ndarray,
    vr: np.ndarray,
    vt: np.ndarray,
    vz: np.ndarray,
    alive: np.ndarray,
    used_slots: int,
) -> DeviceSpecies:
    dev = resolve_device("cpu")
    capacity = len(r)
    return DeviceSpecies(
        capacity,
        used_slots,
        used_slots,
        wp.array(np.ascontiguousarray(r, dtype=np.float64), dtype=wp.float64, device=dev),
        wp.array(np.ascontiguousarray(z, dtype=np.float64), dtype=wp.float64, device=dev),
        wp.array(np.ascontiguousarray(vr, dtype=np.float64), dtype=wp.float64, device=dev),
        wp.array(np.ascontiguousarray(vt, dtype=np.float64), dtype=wp.float64, device=dev),
        wp.array(np.ascontiguousarray(vz, dtype=np.float64), dtype=wp.float64, device=dev),
        wp.array(np.ascontiguousarray(alive, dtype=np.int32), dtype=wp.int32, device=dev),
    )


def _coords_for_cells(grid: Grid2D, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Place each non-negative cell entry at the centre of that cell; inactive entries get arbitrary valid coordinates."""
    _nr, nz = grid.cell_shape
    safe = np.where(cells >= 0, cells, 0)
    ci = safe // nz
    cj = safe % nz
    r = (ci.astype(np.float64) + 0.5) * grid.dr_m
    z = grid.geometry.z_min_m + (cj.astype(np.float64) + 0.5) * grid.dz_m
    return r, z


def _assert_bitwise_state(a, b) -> None:
    for name in ("r_m", "z_m", "vr_m_per_s", "vt_m_per_s", "vz_m_per_s"):
        assert np.array_equal(getattr(a.electrons, name), getattr(b.electrons, name)), f"electrons.{name}"
        assert np.array_equal(getattr(a.ions, name), getattr(b.ions, name)), f"ions.{name}"
    assert np.array_equal(a.surface_charge_c, b.surface_charge_c)
    assert np.array_equal(a.phi_v, b.phi_v)
    assert set(a.cumulative) == set(b.cumulative)
    for key, value in a.cumulative.items():
        assert value == b.cumulative[key], f"cumulative[{key}]: {value} != {b.cumulative[key]}"


# -- config identity and validation --------------------------------------------------------------------------------


def test_coulomb_config_ordering_mode_preserves_config_sha256_and_validates():
    default = CoulombConfig()
    radix = CoulombConfig(ordering_mode="radix")
    rank = CoulombConfig(ordering_mode="rank")
    assert default.ordering_mode == "radix"
    assert radix.to_dict() == default.to_dict()
    assert rank.to_dict() == default.to_dict()
    assert "ordering_mode" not in default.to_dict()

    # Byte-for-byte canonical payload check for default CoulombConfig.to_dict()
    expected_keys = {
        "model", "enabled", "electron_electron", "electron_ion", "ion_ion",
        "cycle_steps", "coulomb_log", "coulomb_log_fixed", "coulomb_log_floor",
        "min_temperature_ev", "method",
    }
    assert set(default.to_dict()) == expected_keys
    assert artifacts.canonical_bytes(radix.to_dict()) == artifacts.canonical_bytes(rank.to_dict())

    grid = Grid2D(CFT_GEOMETRY, 12, 96)
    cfg_default = _discharge_config(grid, coulomb=CoulombConfig())
    cfg_radix = _discharge_config(grid, coulomb=CoulombConfig(ordering_mode="radix"))
    cfg_rank = _discharge_config(grid, coulomb=CoulombConfig(ordering_mode="rank"))
    assert artifacts.config_identity(cfg_default) == artifacts.config_identity(cfg_radix)
    assert artifacts.config_identity(cfg_default) == artifacts.config_identity(cfg_rank)

    # Pre-v2.4.0 Coulomb-off hash pin remains untouched
    cfg_off = PIC2DConfig(
        grid=grid, potentials=BoundaryPotentials(300.0, 0.0), dt_s=5e-12, macro_weight=2e6, seed=3,
        injection=InjectionConfig(0.05, 2.0), seed_plasma=SeedPlasmaConfig(1e16, 5.0), mcc=MCCConfig(1e21),
        poisson=PoissonConfig2D(method="direct"), reference_density_per_m3=1e16, reference_electron_temperature_ev=5.0,
        limits=StabilityLimits(max_cell_debye_ratio=2.0), series_interval_steps=25, coulomb=None,
        anomalous=AnomalousCollisionConfig(1.0 / 16.0), ion_subcycle=4,
    )
    assert artifacts.config_identity(cfg_off) == "9690a3bfb1683749117ac51161a4580e1d55bd2d80ee69e19a7a3fda6cd3caf2"

    # Validation on CoulombConfig and WarpCoulombStage
    for bad in ("quicksort", "RADIX", "", 0, True, None):
        with pytest.raises(PIC2DValidationError):
            CoulombConfig(ordering_mode=bad)  # type: ignore[arg-type]
    with pytest.raises(PIC2DValidationError):
        _make_stage(grid, CoulombConfig(), ordering_mode="merge")


# -- exact permutation parity --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name",
    [
        "empty_species",
        "all_dead_within_slots",
        "single_live_with_holes",
        "boundary_and_clamped_coords",
        "balanced_cells",
        "dense_hotspot",
    ],
)
def test_radix_sort_exact_permutation_parity_across_occupancy_regimes(case_name: str):
    rng = np.random.default_rng(20260905)
    grid = Grid2D(STRAIGHT_GEOMETRY, 8, 8)  # 64 cells
    nr, nz = grid.cell_shape
    n_cells = nr * nz

    if case_name == "empty_species":
        capacity, used_slots = 32, 0
        cells = np.full(capacity, -1, dtype=np.int32)
        r, z = _coords_for_cells(grid, cells)
        alive = np.zeros(capacity, dtype=np.int32)
    elif case_name == "all_dead_within_slots":
        capacity, used_slots = 32, 20
        cells = np.full(capacity, -1, dtype=np.int32)
        r, z = _coords_for_cells(grid, cells)
        alive = np.zeros(capacity, dtype=np.int32)
    elif case_name == "single_live_with_holes":
        capacity, used_slots = 16, 10
        cells = np.full(capacity, -1, dtype=np.int32)
        cells[5] = 19
        # Put an alive flag BEYOND used_slots to verify slot-bound masking!
        r, z = _coords_for_cells(grid, np.where(np.arange(capacity) == 12, 7, cells))
        alive = np.zeros(capacity, dtype=np.int32)
        alive[5] = 1
        alive[12] = 1
    elif case_name == "boundary_and_clamped_coords":
        capacity, used_slots = 12, 10
        r = np.array([-1e-6, 0.0, grid.r_m[-1], grid.r_m[-1] + 1e-6, 0.5 * grid.dr_m, 1.5 * grid.dr_m,
                      0.0, grid.r_m[-1], 3.2 * grid.dr_m, 7.9 * grid.dr_m, 0.0, 0.0], dtype=np.float64)
        z = np.array([grid.geometry.z_min_m - 1e-6, grid.geometry.z_min_m, grid.geometry.z_max_m,
                      grid.geometry.z_max_m + 1e-6, grid.geometry.z_min_m, grid.geometry.z_max_m,
                      grid.geometry.z_max_m, grid.geometry.z_min_m, 2.5 * grid.dz_m, 6.1 * grid.dz_m,
                      0.0, 0.0], dtype=np.float64)
        alive = np.array([1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1], dtype=np.int32)
        ci = np.clip(np.floor(r / grid.dr_m).astype(np.int32), 0, nr - 1)
        cj = np.clip(np.floor((z - grid.geometry.z_min_m) / grid.dz_m).astype(np.int32), 0, nz - 1)
        cells = np.where((np.arange(capacity) < used_slots) & (alive != 0), ci * nz + cj, -1).astype(np.int32)
    elif case_name == "balanced_cells":
        live_cells = np.repeat(np.arange(n_cells, dtype=np.int32), 16)
        holes = np.full(len(live_cells) // 2, -1, dtype=np.int32)
        active_region = np.concatenate((live_cells, holes))
        rng.shuffle(active_region)
        used_slots = len(active_region)
        tail = np.full(128, -1, dtype=np.int32)
        cells = np.concatenate((active_region, tail))
        capacity = len(cells)
        r, z = _coords_for_cells(grid, cells)
        alive = (cells >= 0).astype(np.int32)
        alive[used_slots:] = 1  # out-of-bounds tail marked alive to verify slots[slot] guard
    else:  # dense_hotspot
        capacity, used_slots = 8192, 7500
        cells = rng.integers(0, n_cells, size=capacity, dtype=np.int32)
        cells[:2048] = 0
        cells[4096:6144] = -1
        cells[used_slots:] = -1
        r, z = _coords_for_cells(grid, cells)
        alive = (cells >= 0).astype(np.int32)
        alive[used_slots:used_slots + 100] = 1  # out-of-bounds tail guard

    zeros = np.zeros(capacity, dtype=np.float64)
    sp = _upload_with_holes(r, z, zeros, zeros, zeros, alive, used_slots)
    r_before = sp.r.numpy().copy()
    z_before = sp.z.numpy().copy()
    alive_before = sp.alive_flags.numpy().copy()

    cfg = CoulombConfig(cycle_steps=1)
    stage_radix = _make_stage(grid, cfg, ordering_mode="radix")
    stage_rank = _make_stage(grid, cfg, ordering_mode="rank")
    dev = resolve_device("cpu")

    live = np.flatnonzero(cells >= 0).astype(np.int32)
    expected_order = live[np.lexsort((live, cells[live]))]
    expected_cells = cells[expected_order]
    expected_counts = np.bincount(cells[live], minlength=n_cells).astype(np.int32)
    expected_starts = np.concatenate(([0], np.cumsum(expected_counts))).astype(np.int32)

    for slot_id in (0, 1):
        slots_arr = np.zeros(2, dtype=np.int32)
        slots_arr[slot_id] = used_slots
        slots_dev = wp.array(slots_arr, dtype=wp.int32, device=dev)

        s_rad, c_rad, st_rad = stage_radix.sort_species(sp, slot_id, capacity, slots_dev)
        s_rnk, c_rnk, st_rnk = stage_rank.sort_species(sp, slot_id, capacity, slots_dev)
        wp.synchronize_device(dev)

        starts_rad = st_rad.numpy().copy()
        starts_rnk = st_rnk.numpy().copy()
        n_live = int(starts_rad[n_cells])

        assert np.array_equal(starts_rad, expected_starts)
        assert np.array_equal(starts_rad, starts_rnk)
        assert n_live == len(live)
        assert np.array_equal(s_rad.numpy()[:n_live], expected_order)
        assert np.array_equal(s_rad.numpy()[:n_live], s_rnk.numpy()[:n_live])
        assert np.array_equal(c_rad.numpy()[:n_live], expected_cells)
        assert np.array_equal(c_rad.numpy()[:n_live], c_rnk.numpy()[:n_live])

    # Particle arrays and alive flags were never moved or mutated
    assert np.array_equal(sp.r.numpy(), r_before)
    assert np.array_equal(sp.z.numpy(), z_before)
    assert np.array_equal(sp.alive_flags.numpy(), alive_before)


# -- capacity growth, holes, zero-particle launches, and memory reporting ------------------------------------------


def test_radix_sort_capacity_growth_holes_and_memory_reporting():
    rng = np.random.default_rng(17)
    grid = Grid2D(STRAIGHT_GEOMETRY, 4, 8)  # 32 cells
    cfg = CoulombConfig(cycle_steps=1, ion_ion=True)
    stage_radix = _make_stage(grid, cfg, ordering_mode="radix")
    stage_rank = _make_stage(grid, cfg, ordering_mode="rank")
    dev = resolve_device("cpu")

    assert stage_radix.scratch_capacity == 0
    assert stage_radix.scratch_memory_bytes == 0
    assert stage_radix.device_memory_bytes > 0

    prev_scratch_bytes = 0
    # Grow capacity 16 -> 128 -> 512, then run again at 512 with fewer live slots & holes (stale buffer contents!)
    schedule = [(16, 12, 0.75), (128, 96, 0.70), (512, 420, 0.80), (512, 40, 0.25), (512, 0, 0.0)]
    for step_idx, (cap, used_slots, live_frac) in enumerate(schedule):
        r_e = STRAIGHT_GEOMETRY.bore_radius_m * rng.random(cap) * (1.0 - 1e-9)
        z_e = STRAIGHT_GEOMETRY.z_max_m * rng.random(cap) * (1.0 - 1e-9)
        vr_e = rng.normal(0.0, 1.0e6, cap)
        vt_e = rng.normal(0.0, 1.0e6, cap)
        vz_e = rng.normal(0.0, 1.0e6, cap)
        alive_e = (rng.random(cap) < live_frac).astype(np.int32)

        r_i = STRAIGHT_GEOMETRY.bore_radius_m * rng.random(cap) * (1.0 - 1e-9)
        z_i = STRAIGHT_GEOMETRY.z_max_m * rng.random(cap) * (1.0 - 1e-9)
        vr_i = rng.normal(0.0, 1.0e3, cap)
        vt_i = rng.normal(0.0, 1.0e3, cap)
        vz_i = rng.normal(0.0, 1.0e3, cap)
        alive_i = (rng.random(cap) < live_frac).astype(np.int32)

        e_rad = _upload_with_holes(r_e, z_e, vr_e, vt_e, vz_e, alive_e, used_slots)
        i_rad = _upload_with_holes(r_i, z_i, vr_i, vt_i, vz_i, alive_i, used_slots)
        # Exact copy of device species for the legacy rank stage
        e_rnk = _upload_with_holes(
            r_e.copy(), z_e.copy(), vr_e.copy(), vt_e.copy(), vz_e.copy(), alive_e.copy(), used_slots,
        )
        i_rnk = _upload_with_holes(
            r_i.copy(), z_i.copy(), vr_i.copy(), vt_i.copy(), vz_i.copy(), alive_i.copy(), used_slots,
        )
        slots_dev = wp.array(np.array([used_slots, used_slots], dtype=np.int32), dtype=wp.int32, device=dev)
        seeds = np.zeros(SEED_STREAMS, dtype=np.int32)
        seeds[stage_radix.stream_column] = stream_seed(99, step_idx, stage_radix.stream_column + 1)
        seed_table = wp.array(seeds, dtype=wp.int32, device=dev)
        counter = wp.zeros(1, dtype=wp.int32, device=dev)

        stage_radix.launch(e_rad, i_rad, slots_dev, seed_table, counter, cap, cap, 2.0e-11, True)
        stage_rank.launch(e_rnk, i_rnk, slots_dev, seed_table, counter, cap, cap, 2.0e-11, True)
        wp.synchronize_device(dev)

        for attr in ("r", "z", "vr", "vt", "vz", "alive_flags"):
            assert np.array_equal(getattr(e_rad, attr).numpy(), getattr(e_rnk, attr).numpy()), (step_idx, attr)
            assert np.array_equal(getattr(i_rad, attr).numpy(), getattr(i_rnk, attr).numpy()), (step_idx, attr)
        assert stage_radix.sync_tallies() == stage_rank.sync_tallies()

        # Memory accounting: sorted_e/i + cell_of_sorted_e/i (4 * 4 = 16 B/slot) + sort_keys/values (2 * (8 + 4) = 24 B/slot)
        expected_cap = max(prev_scratch_bytes // 40, cap)
        assert stage_radix.scratch_capacity == expected_cap
        assert stage_radix.scratch_memory_bytes == 40 * expected_cap
        assert stage_radix.scratch_memory_bytes >= prev_scratch_bytes
        prev_scratch_bytes = stage_radix.scratch_memory_bytes

    info_rad = stage_radix.to_dict()
    info_rnk = stage_rank.to_dict()
    assert info_rad["ordering_mode"] == "radix" and "radix" in info_rad["pairing"]
    assert info_rnk["ordering_mode"] == "rank" and "rank" in info_rnk["pairing"]
    assert info_rad["scratch_memory_bytes"] == stage_radix.scratch_memory_bytes
    assert info_rad["device_memory_bytes"] == stage_radix.device_memory_bytes
    assert info_rnk["scratch_memory_bytes"] == stage_rank.scratch_memory_bytes
    assert info_rnk["device_memory_bytes"] == stage_rank.device_memory_bytes

    win_rad = stage_radix.window_sums()
    win_rnk = stage_rank.window_sums()
    assert set(win_rad) == set(win_rnk)
    for k in win_rad:
        assert np.array_equal(win_rad[k], win_rnk[k]), k


def test_zero_particles_and_single_species_coulomb_launches():
    grid = Grid2D(STRAIGHT_GEOMETRY, 4, 8)
    rng = np.random.default_rng(42)
    r_live = STRAIGHT_GEOMETRY.bore_radius_m * rng.random(24) * (1.0 - 1e-9)
    z_live = STRAIGHT_GEOMETRY.z_max_m * rng.random(24) * (1.0 - 1e-9)
    v_e = rng.normal(0.0, 1.0e6, (24, 3))
    v_i = rng.normal(0.0, 1.0e3, (24, 3))
    e_pop = ParticleArrays(r_live, z_live, v_e[:, 0], v_e[:, 1], v_e[:, 2])
    i_pop = ParticleArrays(r_live, z_live, v_i[:, 0], v_i[:, 1], v_i[:, 2])
    empty = ParticleArrays.empty()

    cases = [
        (CoulombConfig(cycle_steps=1, ion_ion=True), empty, empty),
        (CoulombConfig(cycle_steps=1, ion_ion=True), e_pop, empty),
        (CoulombConfig(cycle_steps=1, ion_ion=True), empty, i_pop),
        (CoulombConfig(cycle_steps=1, electron_ion=False, ion_ion=False), e_pop, i_pop),
    ]
    for cfg, electrons, ions in cases:
        stage_radix = _make_stage(grid, cfg, ordering_mode="radix")
        stage_rank = _make_stage(grid, cfg, ordering_mode="rank")
        er, ir, tr = stage_radix.apply_host(electrons, ions, 1.0e-11, seed=13, step=7, accumulate=True)
        ek, ik, tk = stage_rank.apply_host(electrons, ions, 1.0e-11, seed=13, step=7, accumulate=True)
        for name in ("r_m", "z_m", "vr_m_per_s", "vt_m_per_s", "vz_m_per_s"):
            assert np.array_equal(getattr(er, name), getattr(ek, name))
            assert np.array_equal(getattr(ir, name), getattr(ik, name))
        assert tr == tk
        assert tr["coulomb_cycles"] == 1.0
        assert tr["coulomb_electron_cycles"] == float(electrons.count)
        assert tr["coulomb_ion_cycles"] == (float(ions.count) if (cfg.electron_ion or cfg.ion_ion) else 0.0)


# -- full multi-step replay parity (radix vs rank vs numpy CPU reference) ------------------------------------------


def test_multi_step_coulomb_cycle_bitwise_parity_and_numpy_reference():
    # 1) Standalone multi-cycle box with odd & even cell counts, e-e + e-i + i-i, NRL local Coulomb log
    grid_box = Grid2D(STRAIGHT_GEOMETRY, 4, 8)
    rng = np.random.default_rng(101)
    n_e, n_i = 517, 483
    v_th_e = np.sqrt(5.0 * EV_J / ELECTRON_MASS_KG)
    v_th_i = np.sqrt(0.3 * EV_J / XENON_MASS_KG)
    e0 = ParticleArrays(
        STRAIGHT_GEOMETRY.bore_radius_m * np.sqrt(rng.random(n_e)) * (1.0 - 1e-9),
        STRAIGHT_GEOMETRY.z_max_m * rng.random(n_e) * (1.0 - 1e-9),
        rng.normal(0.0, v_th_e, n_e),
        rng.normal(0.0, v_th_e, n_e),
        rng.normal(0.2 * v_th_e, v_th_e, n_e),
    )
    i0 = ParticleArrays(
        STRAIGHT_GEOMETRY.bore_radius_m * np.sqrt(rng.random(n_i)) * (1.0 - 1e-9),
        STRAIGHT_GEOMETRY.z_max_m * rng.random(n_i) * (1.0 - 1e-9),
        rng.normal(0.0, v_th_i, n_i),
        rng.normal(0.0, v_th_i, n_i),
        rng.normal(0.0, v_th_i, n_i),
    )
    cfg_box = CoulombConfig(cycle_steps=1, ion_ion=True)
    stage_rad = _make_stage(grid_box, cfg_box, ordering_mode="radix", weight=1.0e8)
    stage_rnk = _make_stage(grid_box, cfg_box, ordering_mode="rank", weight=1.0e8)

    e_rad, i_rad = e0, i0
    e_rnk, i_rnk = e0, i0
    for step in range(1, 13):
        e_rad, i_rad, t_rad = stage_rad.apply_host(e_rad, i_rad, 5.0e-12, seed=29, step=step, accumulate=True)
        e_rnk, i_rnk, t_rnk = stage_rnk.apply_host(e_rnk, i_rnk, 5.0e-12, seed=29, step=step, accumulate=True)
        assert t_rad == t_rnk
        assert t_rad["coulomb_ee_pairs"] > 0 and t_rad["coulomb_ei_pairs"] > 0 and t_rad["coulomb_ii_pairs"] > 0
        for name in ("r_m", "z_m", "vr_m_per_s", "vt_m_per_s", "vz_m_per_s"):
            assert np.array_equal(getattr(e_rad, name), getattr(e_rnk, name)), (step, name)
            assert np.array_equal(getattr(i_rad, name), getattr(i_rnk, name)), (step, name)
    # Particle coordinates (and thus slot ordering) were never changed
    assert np.array_equal(e_rad.r_m, e0.r_m) and np.array_equal(e_rad.z_m, e0.z_m)
    assert np.array_equal(i_rad.r_m, i0.r_m) and np.array_equal(i_rad.z_m, i0.z_m)

    # 2) Full PIC2D multi-step discharge: bitwise parity between radix & rank on warp-cpu,
    #    plus physical/distributional agreement against the numpy CPU reference (coulomb.py).
    grid = Grid2D(CFT_GEOMETRY, 12, 96)
    field = linear_psi_field_map(grid, 2.0)
    xs = XenonCrossSections.from_file()
    cfg_radix = _discharge_config(grid, coulomb=CoulombConfig(cycle_steps=2, ion_ion=True, ordering_mode="radix"),
                                  ion_subcycle=4, anomalous=AnomalousCollisionConfig(1.0 / 16.0))
    cfg_rank = _discharge_config(grid, coulomb=CoulombConfig(cycle_steps=2, ion_ion=True, ordering_mode="rank"),
                                 ion_subcycle=4, anomalous=AnomalousCollisionConfig(1.0 / 16.0))

    sim_radix = Simulation(cfg_radix, field, backend="warp-cpu", cross_sections=xs)
    sim_rank = Simulation(cfg_rank, field, backend="warp-cpu", cross_sections=xs)
    sim_cpu = Simulation(cfg_radix, field, backend="cpu", cross_sections=xs)

    assert sim_radix.backend.coulomb.ordering_mode == "radix"
    assert sim_rank.backend.coulomb.ordering_mode == "rank"

    sim_radix.run(120, accumulate_from_step=60)
    sim_rank.run(120, accumulate_from_step=60)
    sim_cpu.run(120, accumulate_from_step=60)

    # Bitwise parity between radix and rank on warp-cpu
    _assert_bitwise_state(sim_radix.state, sim_rank.state)
    sums_rad = sim_radix.diagnostic_sums()
    sums_rnk = sim_rank.diagnostic_sums()
    assert set(sums_rad) == set(sums_rnk)
    for k in sums_rad:
        assert np.array_equal(sums_rad[k], sums_rnk[k]), f"diagnostic_sums[{k}]"
    assert len(sim_radix.series) == len(sim_rank.series)
    for rec_a, rec_b in zip(sim_radix.series, sim_rank.series, strict=True):
        assert rec_a.to_dict() == rec_b.to_dict()

    # Distributional and conservation parity against numpy CPU reference (coulomb.py)
    c_rad = sim_radix.state.cumulative
    c_cpu = sim_cpu.state.cumulative
    assert set(COULOMB_KEYS) <= set(c_rad)
    assert c_rad["coulomb_cycles"] == c_cpu["coulomb_cycles"] == 60.0
    for key in ("coulomb_ee_pairs", "coulomb_ei_pairs", "coulomb_ii_pairs", "coulomb_electron_cycles"):
        assert c_rad[key] > 0 and abs(c_rad[key] - c_cpu[key]) <= 0.15 * max(c_rad[key], c_cpu[key]), key
    assert c_rad["coulomb_ee_lnl_sum"] / c_rad["coulomb_ee_pairs"] == pytest.approx(
        c_cpu["coulomb_ee_lnl_sum"] / c_cpu["coulomb_ee_pairs"], rel=0.05
    )
    assert sim_radix.state.electrons.count == pytest.approx(sim_cpu.state.electrons.count, rel=0.15)


# -- checkpoint save / resume parity (including cross-mode resume) -------------------------------------------------


def test_checkpoint_save_and_resume_parity_across_radix_and_rank(tmp_path: Path):
    grid = Grid2D(CFT_GEOMETRY, 12, 96)
    field = linear_psi_field_map(grid, 2.0)
    xs = XenonCrossSections.from_file()

    # 1) Full e-e + e-i + i-i discharge: checkpoint saved from radix and rank are byte-identical;
    #    resuming the checkpoint into either radix or rank produces bitwise-identical continuations.
    cfg_radix = _discharge_config(
        grid, coulomb=CoulombConfig(cycle_steps=2, ion_ion=True, ordering_mode="radix"),
        series=20, device_sync_steps=20, ion_subcycle=4,
    )
    cfg_rank = _discharge_config(
        grid, coulomb=CoulombConfig(cycle_steps=2, ion_ion=True, ordering_mode="rank"),
        series=20, device_sync_steps=20, ion_subcycle=4,
    )

    sim_radix = Simulation(cfg_radix, field, backend="warp-cpu", cross_sections=xs)
    sim_rank = Simulation(cfg_rank, field, backend="warp-cpu", cross_sections=xs)
    sim_radix.run(60)
    sim_rank.run(60)
    json_rad, npz_rad = artifacts.save_checkpoint(
        tmp_path / "rad", "step60", sim_radix.state, cfg_radix,
        field_sha256=field.sha256, cross_section_sha256=xs.payload_sha256, backend="warp-cpu",
    )
    json_rnk, npz_rnk = artifacts.save_checkpoint(
        tmp_path / "rnk", "step60", sim_rank.state, cfg_rank,
        field_sha256=field.sha256, cross_section_sha256=xs.payload_sha256, backend="warp-cpu",
    )
    assert npz_rad.read_bytes() == npz_rnk.read_bytes()
    assert artifacts.read_canonical_json(json_rad)["config_sha256"] == artifacts.read_canonical_json(json_rnk)["config_sha256"]

    # Uninterrupted continuation: radix == rank bitwise through step 120
    sim_radix.run(60)
    sim_rank.run(60)
    _assert_bitwise_state(sim_radix.state, sim_rank.state)

    # Resume the radix checkpoint into fresh radix and rank simulations (cross-mode resume)
    loaded_radix = artifacts.load_checkpoint(
        json_rad, cfg_radix, field_sha256=field.sha256, cross_section_sha256=xs.payload_sha256,
    )
    resumed_radix = Simulation(cfg_radix, field, backend="warp-cpu", cross_sections=xs)
    resumed_radix.load_state(loaded_radix)
    resumed_radix.run(60)

    loaded_rank = artifacts.load_checkpoint(
        json_rad, cfg_rank, field_sha256=field.sha256, cross_section_sha256=xs.payload_sha256,
    )
    resumed_rank = Simulation(cfg_rank, field, backend="warp-cpu", cross_sections=xs)
    resumed_rank.load_state(loaded_rank)
    resumed_rank.run(60)

    assert resumed_radix.state.step == resumed_rank.state.step == 120
    assert resumed_radix.state.cumulative["coulomb_cycles"] == 60.0
    _assert_bitwise_state(resumed_radix.state, resumed_rank.state)

    # 2) Capacity-independent e-e run: uninterrupted run and resumed radix/rank runs are all bitwise identical
    cfg_ee_radix = _discharge_config(
        grid, coulomb=CoulombConfig(cycle_steps=2, electron_ion=False, ion_ion=False, ordering_mode="radix"),
        series=20, device_sync_steps=20, ion_subcycle=4,
    )
    cfg_ee_rank = _discharge_config(
        grid, coulomb=CoulombConfig(cycle_steps=2, electron_ion=False, ion_ion=False, ordering_mode="rank"),
        series=20, device_sync_steps=20, ion_subcycle=4,
    )
    ee_full = Simulation(cfg_ee_radix, field, backend="warp-cpu", cross_sections=xs)
    ee_full.run(60)
    ee_json, _ = artifacts.save_checkpoint(
        tmp_path / "ee", "step60", ee_full.state, cfg_ee_radix,
        field_sha256=field.sha256, cross_section_sha256=xs.payload_sha256, backend="warp-cpu",
    )
    ee_full.run(60)

    ee_resumed_rad = Simulation(cfg_ee_radix, field, backend="warp-cpu", cross_sections=xs)
    ee_resumed_rad.load_state(
        artifacts.load_checkpoint(ee_json, cfg_ee_radix, field_sha256=field.sha256, cross_section_sha256=xs.payload_sha256)
    )
    ee_resumed_rad.run(60)

    ee_resumed_rnk = Simulation(cfg_ee_rank, field, backend="warp-cpu", cross_sections=xs)
    ee_resumed_rnk.load_state(
        artifacts.load_checkpoint(ee_json, cfg_ee_rank, field_sha256=field.sha256, cross_section_sha256=xs.payload_sha256)
    )
    ee_resumed_rnk.run(60)

    _assert_bitwise_state(ee_full.state, ee_resumed_rad.state)
    _assert_bitwise_state(ee_full.state, ee_resumed_rnk.state)
