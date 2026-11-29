"""Workstream 2 regressions: reduced device-to-host transfers and split step/export profiling.

Covers:
* single-element (4-byte) compaction count downloads in ``WarpBackend._compact`` and ``WarpNeutralModel.compact``,
  preserving stable compaction order, ledger count checks, empty-species, all-dead, and capacity-growth paths;
* live-prefix particle downloads in ``WarpBackend._download`` and ``WarpNeutralModel.download`` (no full-capacity
  device-to-host copies when ``n < capacity``; zero transfers when ``n == 0``);
* device-gathered far-field boundary transfers in ``WarpBackend.far_field_window_sums`` (bitwise match to full-grid
  slicing without downloading full 2D node arrays);
* ``Simulation.advance()`` (device-resident stepping without particle export) + explicit ``Simulation.export_state()``
  matching ``Simulation.run()`` bitwise, plus ``last_timing_breakdown`` structure and D2H byte tracking;
* exact ``config_sha256``, ledger, and checkpoint parity across CPU and Warp CPU backends.
"""

from __future__ import annotations

from math import pi
from pathlib import Path

import numpy as np
import pytest

warp = pytest.importorskip("warp")

from cft_revival.pic2d import artifacts  # noqa: E402
from cft_revival.pic2d.cross_sections_xe import CollisionSetConfig  # noqa: E402
from cft_revival.pic2d.fields import linear_psi_field_map, uniform_field_map  # noqa: E402
from cft_revival.pic2d.mcc import MCCConfig, XenonCrossSections  # noqa: E402
from cft_revival.pic2d.mesh import build_mesh_masks  # noqa: E402
from cft_revival.pic2d.models import (  # noqa: E402
    BoundaryPotentials,
    ChannelGeometry,
    Grid2D,
    PIC2DValidationError,
    ParticleArrays,
    PoissonConfig2D,
    StabilityLimits,
)
from cft_revival.pic2d.neutrals import effusion_coefficient_m3_per_s, feed_for_density  # noqa: E402
from cft_revival.pic2d.neutrals_spatial import (  # noqa: E402
    STATE_GROUND,
    STATE_METASTABLE,
    MetastableConfig,
    NeutralParticles,
    SpatialNeutralConfig,
    SpatialNeutralState,
)
from cft_revival.pic2d.simulation import (  # noqa: E402
    CathodeConfig,
    InjectionConfig,
    PIC2DConfig,
    PlumeBoundaryGateConfig,
    SeedPlasmaConfig,
    Simulation,
    SimulationState,
)

CFT_GEOMETRY = ChannelGeometry(2.0e-3, 0.0, 24.0e-3, 18.0e-3, 3.0e-3)
PLUME_GEOMETRY = ChannelGeometry(
    2.0e-3, 0.0, 12.0e-3, 9.0e-3, 3.0e-3,
    plume_radius_m=6.0e-3, plume_length_m=6.0e-3, body_dielectric_radius_m=4.0e-3,
)
BRANCHING = (0.45, 0.35, 0.5, 0.35)


def _channel_config(grid: Grid2D, *, mcc: bool = True, injection: bool = True, series: int = 25, sync: int | None = None) -> PIC2DConfig:
    return PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(300.0, 0.0),
        dt_s=5e-12,
        macro_weight=2e6,
        seed=3,
        injection=InjectionConfig(0.05, 2.0) if injection else None,
        seed_plasma=SeedPlasmaConfig(1e16, 5.0),
        mcc=MCCConfig(1e21) if mcc else None,
        poisson=PoissonConfig2D(method="direct"),
        reference_density_per_m3=1e16,
        reference_electron_temperature_ev=5.0,
        limits=StabilityLimits(max_cell_debye_ratio=2.0),
        series_interval_steps=series,
        device_sync_steps=sync,
        ion_subcycle=4,
    )


def _plume_config(grid: Grid2D, *, mcc: bool = True, cathode: bool = True, series: int = 25) -> PIC2DConfig:
    geometry = grid.geometry
    return PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(300.0, 0.0),
        dt_s=5e-12,
        macro_weight=2e6,
        seed=5,
        cathode=CathodeConfig(
            r_inner_m=geometry.exit_radius_m * 0.5,
            r_outer_m=geometry.exit_radius_m * 1.2,
            z_start_m=geometry.z_max_m + 0.5e-3,
            z_end_m=geometry.z_max_m + 2.5e-3,
            electron_temperature_ev=2.0,
            current_a=0.05,
        ) if cathode else None,
        seed_plasma=SeedPlasmaConfig(1e15, 5.0, 1.0, region="channel"),
        mcc=MCCConfig(5e20) if mcc else None,
        poisson=PoissonConfig2D(method="direct"),
        reference_density_per_m3=1e15,
        reference_electron_temperature_ev=5.0,
        limits=StabilityLimits(max_cell_debye_ratio=2.0),
        series_interval_steps=series,
        ion_subcycle=4,
        plume_boundary_gate=PlumeBoundaryGateConfig(max_charge_fraction=0.5, enforce_after_s=1e-3, window_steps=25),
    )


def _spatial_config(grid: Grid2D, collision_set: CollisionSetConfig, *, series: int = 25) -> PIC2DConfig:
    geometry = grid.geometry
    feed = feed_for_density(1.0e20, pi * geometry.exit_radius_m**2, 300.0)
    n_exit = feed / effusion_coefficient_m3_per_s(pi * geometry.exit_radius_m**2, 300.0)
    volume = pi * geometry.bore_radius_m**2 * geometry.channel_length_m
    neutrals = SpatialNeutralConfig(
        feed, n_exit * volume / 4000.0, 5, time_acceleration=100.0, wall_temperature_k=500.0,
        metastables=MetastableConfig(BRANCHING),
    )
    return PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(300.0, 0.0),
        dt_s=5e-12,
        macro_weight=2e6,
        seed=3,
        injection=InjectionConfig(0.05, 2.0),
        seed_plasma=SeedPlasmaConfig(1e16, 5.0, 1.0),
        mcc=MCCConfig(2.0e21, collision_set=collision_set),
        poisson=PoissonConfig2D(method="direct"),
        reference_density_per_m3=1e16,
        reference_electron_temperature_ev=5.0,
        limits=StabilityLimits(max_cell_debye_ratio=2.0),
        series_interval_steps=series,
        ion_subcycle=4,
        neutrals_spatial=neutrals,
    )


def _assert_states_bitwise_equal(a: SimulationState, b: SimulationState) -> None:
    assert a.step == b.step
    assert a.time_s == b.time_s
    assert a.injection_carry == b.injection_carry
    assert a.cumulative == b.cumulative
    np.testing.assert_array_equal(a.phi_v, b.phi_v)
    np.testing.assert_array_equal(a.surface_charge_c, b.surface_charge_c)
    for species_name in ("electrons", "ions"):
        sa, sb = getattr(a, species_name), getattr(b, species_name)
        assert sa.count == sb.count
        for field_name in ("r_m", "z_m", "vr_m_per_s", "vt_m_per_s", "vz_m_per_s"):
            np.testing.assert_array_equal(getattr(sa, field_name), getattr(sb, field_name), err_msg=f"{species_name}.{field_name}")
    if a.neutral is None:
        assert b.neutral is None
    else:
        assert b.neutral is not None
        assert a.neutral.density_per_m3 == b.neutral.density_per_m3
        assert a.neutral.ledger == b.neutral.ledger
    if a.neutral_particles is None:
        assert b.neutral_particles is None
    else:
        assert b.neutral_particles is not None
        assert a.neutral_particles.neutral_time_s == b.neutral_particles.neutral_time_s
        assert a.neutral_particles.substeps == b.neutral_particles.substeps
        pa, pb = a.neutral_particles.particles, b.neutral_particles.particles
        assert pa.count == pb.count
        for field_name in ("r_m", "z_m", "vr_m_per_s", "vt_m_per_s", "vz_m_per_s", "weight", "state"):
            np.testing.assert_array_equal(getattr(pa, field_name), getattr(pb, field_name), err_msg=f"neutral.{field_name}")
        for cell_key in SpatialNeutralState.CELL_ARRAY_KEYS:
            np.testing.assert_array_equal(getattr(a.neutral_particles, cell_key), getattr(b.neutral_particles, cell_key), err_msg=cell_key)


@pytest.fixture(scope="module")
def channel_grid() -> Grid2D:
    return Grid2D(CFT_GEOMETRY, 12, 96)


@pytest.fixture(scope="module")
def channel_field(channel_grid: Grid2D):
    return linear_psi_field_map(channel_grid, 2.0)


@pytest.fixture(scope="module")
def plume_grid() -> Grid2D:
    return Grid2D(PLUME_GEOMETRY, 12, 36)


@pytest.fixture(scope="module")
def xs() -> XenonCrossSections:
    return XenonCrossSections.from_file()


@pytest.fixture(scope="module")
def collision_set() -> CollisionSetConfig:
    return CollisionSetConfig.xe_collision_set_v2()


@pytest.fixture(scope="module")
def xs_v2(collision_set: CollisionSetConfig) -> XenonCrossSections:
    return collision_set.load_electron_cross_sections()


# ----------------------------------------------------------------------------------------------------------------------
# 1. Single-element count downloads in compaction (WarpBackend._compact & WarpNeutralModel.compact)
# ----------------------------------------------------------------------------------------------------------------------

def test_warp_backend_compact_downloads_single_int32_and_preserves_order_and_checks(channel_grid, channel_field, xs, monkeypatch):
    config = _channel_config(channel_grid)
    sim = Simulation(config, channel_field, cross_sections=xs, backend="warp-cpu", device="cpu")
    backend = sim.backend
    species = backend.species["e"]
    # Grow capacity well above live/used count so any full-capacity download stands out clearly.
    species = backend._grow(species, 4096)
    backend.species["e"] = species
    assert species.capacity >= 4096

    used = 37
    rng = np.random.default_rng(123)
    r = rng.uniform(1e-4, 1e-3, size=used)
    z = rng.uniform(1e-3, 1e-2, size=used)
    vr = rng.normal(0.0, 1e5, size=used)
    vt = rng.normal(0.0, 1e5, size=used)
    vz = rng.normal(0.0, 1e5, size=used)
    # Mix of holes including leading dead, trailing dead, and interior dead slots.
    alive_mask = np.zeros(used, dtype=np.int32)
    alive_indices = np.array([2, 3, 7, 11, 15, 22, 23, 29, 34], dtype=np.int32)
    alive_mask[alive_indices] = 1
    expected_alive = int(alive_mask.sum())

    for arr, dst in zip((r, z, vr, vt, vz), (species.r, species.z, species.vr, species.vt, species.vz)):
        warp.copy(dst, warp.array(arr, dtype=warp.float64, device=backend.device), count=used)
    species.alive_flags.zero_()
    warp.copy(species.alive_flags, warp.array(alive_mask, dtype=warp.int32, device=backend.device), count=used)
    backend._set_slots(used, backend.species["i"].alive)
    species.bound = used

    numpy_sizes: list[int] = []
    copy_to_host_sizes: list[int] = []
    orig_numpy = warp.array.numpy
    orig_copy = warp.copy

    def tracked_numpy(self, *args, **kwargs):
        numpy_sizes.append(int(self.size))
        return orig_numpy(self, *args, **kwargs)

    def tracked_copy(dest, src, dest_offset=0, src_offset=0, count=0, stream=None):
        if dest is backend._count_host:
            copy_to_host_sizes.append(int(count if count > 0 else src.size))
        return orig_copy(dest, src, dest_offset=dest_offset, src_offset=src_offset, count=count, stream=stream)

    monkeypatch.setattr(warp.array, "numpy", tracked_numpy)
    monkeypatch.setattr(warp, "copy", tracked_copy)

    d2h_before = backend.transfer_bytes_d2h
    backend._compact(species, 0, used, expected_alive)
    d2h_delta = backend.transfer_bytes_d2h - d2h_before

    assert d2h_delta == 4
    assert copy_to_host_sizes == [1]
    assert numpy_sizes == [1], f"expected only 1-element scalar read during _compact, got sizes {numpy_sizes}"
    assert species.alive == expected_alive and species.bound == expected_alive

    monkeypatch.undo()
    downloaded = backend._download(species)
    np.testing.assert_array_equal(downloaded.r_m, r[alive_indices])
    np.testing.assert_array_equal(downloaded.z_m, z[alive_indices])
    np.testing.assert_array_equal(downloaded.vr_m_per_s, vr[alive_indices])
    np.testing.assert_array_equal(downloaded.vt_m_per_s, vt[alive_indices])
    np.testing.assert_array_equal(downloaded.vz_m_per_s, vz[alive_indices])

    # Count mismatch still fails closed.
    backend._set_slots(expected_alive, backend.species["i"].alive)
    with pytest.raises(PIC2DValidationError, match="disagrees with the host ledger"):
        backend._compact(species, 0, expected_alive, expected_alive + 1)

    # All-dead slots (used > 0, expected_alive == 0).
    species.alive_flags.zero_()
    backend._set_slots(used, backend.species["i"].alive)
    d2h_before = backend.transfer_bytes_d2h
    backend._compact(species, 0, used, 0)
    assert backend.transfer_bytes_d2h - d2h_before == 4
    assert species.alive == 0 and species.bound == 0

    # Empty species (used == 0): zero bytes transferred, fail-closed on non-zero ledger.
    d2h_before = backend.transfer_bytes_d2h
    backend._compact(species, 0, 0, 0)
    assert backend.transfer_bytes_d2h - d2h_before == 0
    assert species.alive == 0 and species.bound == 0
    with pytest.raises(PIC2DValidationError, match="host ledger expects live particles"):
        backend._compact(species, 0, 0, 1)


def test_warp_neutral_compact_and_download_avoid_full_capacity_transfers(channel_grid, channel_field, collision_set, xs_v2, monkeypatch):
    config = _spatial_config(channel_grid, collision_set)
    sim = Simulation(config, channel_field, cross_sections=xs_v2, backend="warp-cpu", device="cpu")
    model = sim.backend.neutral_model
    model.grow(8192)
    assert model.capacity >= 8192

    used = 45
    rng = np.random.default_rng(77)
    r = rng.uniform(1e-4, 1e-3, size=used)
    z = rng.uniform(1e-3, 1e-2, size=used)
    vr = rng.normal(0.0, 200.0, size=used)
    vt = rng.normal(0.0, 200.0, size=used)
    vz = rng.normal(0.0, 200.0, size=used)
    w = rng.uniform(1e5, 2e5, size=used)
    state_arr = np.where(np.arange(used) % 3 == 0, STATE_METASTABLE, STATE_GROUND).astype(np.int32)
    alive_mask = np.zeros(used, dtype=np.int32)
    keep = np.array([0, 4, 9, 12, 18, 25, 31, 40, 44], dtype=np.int32)
    alive_mask[keep] = 1

    for arr, dst in zip((r, z, vr, vt, vz, w, state_arr, alive_mask), model.arrays, strict=True):
        dst.zero_()
        dtype = warp.int32 if dst.dtype == warp.int32 else warp.float64
        warp.copy(dst, warp.array(arr, dtype=dtype, device=model.device), count=used)
    warp.copy(model.nslots, warp.array(np.array([used], dtype=np.int32), dtype=warp.int32, device=model.device))

    numpy_sizes: list[int] = []
    orig_numpy = warp.array.numpy

    def tracked_numpy(self, *args, **kwargs):
        numpy_sizes.append(int(self.size))
        return orig_numpy(self, *args, **kwargs)

    monkeypatch.setattr(warp.array, "numpy", tracked_numpy)
    d2h_before = model.d2h_bytes
    model.compact()
    assert model.d2h_bytes - d2h_before == 8  # nslots (4 B) + scan_offsets[used-1] (4 B)
    assert numpy_sizes == [1, 1], f"expected only 1-element scalar reads during neutral compact, got {numpy_sizes}"
    assert model.alive_count == keep.size

    # Live-prefix download: particle arrays must be sliced to [:keep.size], never capacity.
    numpy_sizes.clear()
    d2h_before = model.d2h_bytes
    downloaded = model.download()
    expected_bytes = keep.size * (6 * 8 + 4) + 13 * model.n_cells * 8
    assert model.d2h_bytes - d2h_before == expected_bytes
    assert max(numpy_sizes) < model.capacity
    assert numpy_sizes[:7] == [keep.size] * 7
    np.testing.assert_array_equal(downloaded.particles.r_m, r[keep])
    np.testing.assert_array_equal(downloaded.particles.z_m, z[keep])
    np.testing.assert_array_equal(downloaded.particles.vr_m_per_s, vr[keep])
    np.testing.assert_array_equal(downloaded.particles.vt_m_per_s, vt[keep])
    np.testing.assert_array_equal(downloaded.particles.vz_m_per_s, vz[keep])
    np.testing.assert_array_equal(downloaded.particles.weight, w[keep])
    np.testing.assert_array_equal(downloaded.particles.state, state_arr[keep])

    # Empty neutral population: compact and download transfer zero particle elements.
    model.alive.zero_()
    warp.copy(model.nslots, warp.array(np.array([0], dtype=np.int32), dtype=warp.int32, device=model.device))
    numpy_sizes.clear()
    model.compact()
    assert model.alive_count == 0
    assert numpy_sizes == [1]

    numpy_sizes.clear()
    empty_dl = model.download()
    assert empty_dl.particles.count == 0
    assert len(numpy_sizes) == 13 and all(sz == model.n_cells for sz in numpy_sizes)


# ----------------------------------------------------------------------------------------------------------------------
# 2. Live-prefix particle downloads (WarpBackend._download)
# ----------------------------------------------------------------------------------------------------------------------

def test_warp_backend_download_slices_live_prefix_before_host_copy(channel_grid, channel_field, xs, monkeypatch):
    config = _channel_config(channel_grid)
    sim = Simulation(config, channel_field, cross_sections=xs, backend="warp-cpu", device="cpu")
    backend = sim.backend
    species = backend._grow(backend.species["e"], 4096)
    backend.species["e"] = species
    assert species.capacity >= 4096

    n = 19
    rng = np.random.default_rng(99)
    expected = [
        rng.uniform(1e-4, 1e-3, size=n),
        rng.uniform(1e-3, 1e-2, size=n),
        rng.normal(0.0, 1e5, size=n),
        rng.normal(0.0, 1e5, size=n),
        rng.normal(0.0, 1e5, size=n),
    ]
    for arr, dst in zip(expected, (species.r, species.z, species.vr, species.vt, species.vz)):
        warp.copy(dst, warp.array(arr, dtype=warp.float64, device=backend.device), count=n)
    species.alive = n
    species.bound = n

    numpy_sizes: list[int] = []
    orig_numpy = warp.array.numpy

    def tracked_numpy(self, *args, **kwargs):
        numpy_sizes.append(int(self.size))
        return orig_numpy(self, *args, **kwargs)

    monkeypatch.setattr(warp.array, "numpy", tracked_numpy)
    d2h_before = backend.transfer_bytes_d2h
    downloaded = backend._download(species)
    assert backend.transfer_bytes_d2h - d2h_before == 5 * n * 8
    assert numpy_sizes == [n] * 5, f"expected 5 prefix downloads of size {n}, got {numpy_sizes}"

    for arr, actual in zip(expected, (downloaded.r_m, downloaded.z_m, downloaded.vr_m_per_s, downloaded.vt_m_per_s, downloaded.vz_m_per_s)):
        np.testing.assert_array_equal(actual, arr)

    # Returned arrays must own their memory (mutating them must not corrupt device arrays).
    downloaded.r_m[:] = -999.0
    monkeypatch.undo()
    re_downloaded = backend._download(species)
    np.testing.assert_array_equal(re_downloaded.r_m, expected[0])

    # Empty species downloads 0 bytes and makes 0 .numpy() calls.
    species.alive = 0
    species.bound = 0
    numpy_sizes.clear()
    monkeypatch.setattr(warp.array, "numpy", tracked_numpy)
    d2h_before = backend.transfer_bytes_d2h
    empty = backend._download(species)
    assert empty.count == 0
    assert numpy_sizes == []
    assert backend.transfer_bytes_d2h - d2h_before == 0


# ----------------------------------------------------------------------------------------------------------------------
# 3. Far-field boundary gather transfer (WarpBackend.far_field_window_sums)
# ----------------------------------------------------------------------------------------------------------------------

def test_far_field_window_sums_gathers_boundary_only_and_matches_bitwise(plume_grid, xs, monkeypatch):
    config = _plume_config(plume_grid, series=10)
    field = uniform_field_map(plume_grid, 0.02)
    sim = Simulation(config, field, cross_sections=xs, backend="warp-cpu", device="cpu")
    sim.advance(20, accumulate_from_step=0)
    backend = sim.backend

    far_count = int(backend._far_flat.size)
    assert 0 < far_count < backend.node_count // 4

    # Reference values directly from full arrays.
    ref_e = backend.d_n_e.numpy()[backend._far_flat].copy()
    ref_i = backend.d_n_i.numpy()[backend._far_flat].copy()

    numpy_sizes: list[int] = []
    copy_sizes: list[int] = []
    orig_numpy = warp.array.numpy
    orig_copy = warp.copy

    def tracked_numpy(self, *args, **kwargs):
        numpy_sizes.append(int(self.size))
        return orig_numpy(self, *args, **kwargs)

    def tracked_copy(dest, src, dest_offset=0, src_offset=0, count=0, stream=None):
        copy_sizes.append(int(count if count > 0 else src.size))
        return orig_copy(dest, src, dest_offset=dest_offset, src_offset=src_offset, count=count, stream=stream)

    monkeypatch.setattr(warp.array, "numpy", tracked_numpy)
    monkeypatch.setattr(warp, "copy", tracked_copy)

    d2h_before = backend.transfer_bytes_d2h
    got_e, got_i, diag_steps, gen = backend.far_field_window_sums()
    d2h_delta = backend.transfer_bytes_d2h - d2h_before

    assert d2h_delta == 2 * far_count * 8
    assert d2h_delta < backend.node_count * 8  # strictly smaller than even ONE full node array
    assert copy_sizes == [2 * far_count]
    assert numpy_sizes == [2 * far_count], f"full node arrays must not be downloaded, got sizes {numpy_sizes}"
    assert diag_steps == 20 and gen == 0
    np.testing.assert_array_equal(got_e, ref_e)
    np.testing.assert_array_equal(got_i, ref_i)


def test_far_field_window_sums_empty_on_channel_grid(channel_grid, channel_field, xs, monkeypatch):
    config = _channel_config(channel_grid, series=10)
    sim = Simulation(config, channel_field, cross_sections=xs, backend="warp-cpu", device="cpu")
    sim.advance(10, accumulate_from_step=0)
    backend = sim.backend

    numpy_sizes: list[int] = []
    orig_numpy = warp.array.numpy
    monkeypatch.setattr(warp.array, "numpy", lambda self, *a, **kw: (numpy_sizes.append(int(self.size)), orig_numpy(self, *a, **kw))[1])

    d2h_before = backend.transfer_bytes_d2h
    got_e, got_i, diag_steps, gen = backend.far_field_window_sums()
    assert got_e.shape == (0,) and got_i.shape == (0,)
    assert got_e.dtype == np.float64 and got_i.dtype == np.float64
    assert diag_steps == 10 and gen == 0
    assert numpy_sizes == []
    assert backend.transfer_bytes_d2h - d2h_before == 0


# ----------------------------------------------------------------------------------------------------------------------
# 4. CPU vs Warp CPU parity across holes, empty species, capacity growth, plume, and checkpoints
# ----------------------------------------------------------------------------------------------------------------------

def test_collisionless_plume_parity_cpu_vs_warp_cpu_including_far_field_sums(plume_grid):
    """Deterministic (collisionless, no injection) plume run: Warp CPU reproduces CPU reference across wall/exit holes."""

    config = _plume_config(plume_grid, mcc=False, cathode=False, series=10)
    field = uniform_field_map(plume_grid, 0.02)
    cpu_sim = Simulation(config, field, backend="cpu")
    warp_sim = Simulation(config, field, backend="warp-cpu", device="cpu")

    cpu_state = cpu_sim.run(30, accumulate_from_step=0)
    warp_state = warp_sim.run(30, accumulate_from_step=0)

    # Exact particle counts and wall/exit/anode absorption tallies (holes compacted identically).
    assert warp_state.electrons.count == cpu_state.electrons.count
    assert warp_state.ions.count == cpu_state.ions.count
    for key in ("anode_electrons", "anode_ions", "exit_electrons", "exit_ions", "wall_electrons", "wall_ions"):
        assert warp_state.cumulative[key] == cpu_state.cumulative[key], key
    assert cpu_state.cumulative["wall_electrons"] + cpu_state.cumulative["exit_electrons"] + cpu_state.cumulative["anode_electrons"] > 0

    np.testing.assert_allclose(warp_state.phi_v, cpu_state.phi_v, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(warp_state.surface_charge_c, cpu_state.surface_charge_c, rtol=1e-12, atol=1e-24)
    for field_name in ("r_m", "z_m", "vr_m_per_s", "vt_m_per_s", "vz_m_per_s"):
        np.testing.assert_allclose(getattr(warp_state.electrons, field_name), getattr(cpu_state.electrons, field_name), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(getattr(warp_state.ions, field_name), getattr(cpu_state.ions, field_name), rtol=1e-12, atol=1e-12)

    cpu_far_e, cpu_far_i, cpu_steps, cpu_gen = cpu_sim.backend.far_field_window_sums()
    warp_far_e, warp_far_i, warp_steps, warp_gen = warp_sim.backend.far_field_window_sums()
    assert (warp_steps, warp_gen) == (cpu_steps, cpu_gen)
    np.testing.assert_allclose(warp_far_e, cpu_far_e, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(warp_far_i, cpu_far_i, rtol=1e-12, atol=1e-12)


def test_capacity_growth_and_checkpoint_resume_bitwise_on_warp_cpu(tmp_path: Path, channel_grid, channel_field, collision_set, xs_v2):
    """Forcing capacity growth (small initial capacity / strong injection + spatial neutrals) replays checkpoints bitwise."""

    config = _spatial_config(channel_grid, collision_set, series=25)
    sim_full = Simulation(config, channel_field, cross_sections=xs_v2, backend="warp-cpu", device="cpu")
    sim_full.advance(50, accumulate_from_step=0)
    mid_state = sim_full.export_state()
    sim_full.advance(50, accumulate_from_step=0)
    full_state = sim_full.export_state()

    json_path, _ = artifacts.save_checkpoint(
        tmp_path, "ck_warp", mid_state, config,
        field_sha256=channel_field.sha256, cross_section_sha256=xs_v2.payload_sha256, backend="warp-cpu", field=channel_field,
    )
    loaded = artifacts.load_checkpoint(json_path, config, field_sha256=channel_field.sha256, cross_section_sha256=xs_v2.payload_sha256)
    resumed = Simulation(config, channel_field, cross_sections=xs_v2, backend="warp-cpu", device="cpu")
    resumed.load_state(loaded)
    resumed_state = resumed.run(50, accumulate_from_step=0)

    _assert_states_bitwise_equal(resumed_state, full_state)


# ----------------------------------------------------------------------------------------------------------------------
# 5. Simulation.advance() vs Simulation.run() bitwise parity & split timing breakdown
# ----------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("backend", ["cpu", "warp-cpu"])
def test_simulation_advance_then_export_matches_run_bitwise_and_avoids_chunk_exports(backend, channel_grid, channel_field, xs, monkeypatch):
    config = _channel_config(channel_grid, series=25)
    sim_run = Simulation(config, channel_field, cross_sections=xs, backend=backend, device="cpu")
    sim_adv = Simulation(config, channel_field, cross_sections=xs, backend=backend, device="cpu")

    state_run = sim_run.run(50, accumulate_from_step=25)

    # Track export_state calls during multi-chunk advance().
    export_calls = 0
    orig_export = sim_adv.backend.export_state

    def counting_export():
        nonlocal export_calls
        export_calls += 1
        return orig_export()

    monkeypatch.setattr(sim_adv.backend, "export_state", counting_export)
    tally_1 = sim_adv.advance(25, accumulate_from_step=25)
    tally_2 = sim_adv.advance(25, accumulate_from_step=25)
    assert export_calls == 0, "Simulation.advance() must not export particle state"
    assert tally_1 is not None and tally_2 is not None

    timing_adv = sim_adv.last_timing_breakdown
    assert timing_adv is not None
    expected_keys = {
        "steps", "step_wall_s", "sync_wall_s", "record_wall_s", "export_wall_s",
        "total_wall_s", "advance_d2h_bytes", "export_d2h_bytes", "total_d2h_bytes", "sync_count",
    }
    assert expected_keys <= set(timing_adv)
    assert timing_adv["steps"] == 25
    assert timing_adv["export_wall_s"] == 0.0
    assert timing_adv["export_d2h_bytes"] == 0
    assert timing_adv["total_d2h_bytes"] == timing_adv["advance_d2h_bytes"]
    for key in ("step_wall_s", "sync_wall_s", "record_wall_s", "total_wall_s"):
        assert np.isfinite(timing_adv[key]) and timing_adv[key] >= 0.0

    # Now explicitly export and compare bitwise against Simulation.run().
    state_adv = sim_adv.export_state()
    assert export_calls == 1
    _assert_states_bitwise_equal(state_adv, state_run)
    assert len(sim_adv.series) == len(sim_run.series)
    for rec_a, rec_r in zip(sim_adv.series, sim_run.series, strict=True):
        assert rec_a.to_dict() == rec_r.to_dict()

    sa, sr = sim_adv.diagnostic_sums(), sim_run.diagnostic_sums()
    for key in sr:
        np.testing.assert_array_equal(sa[key], sr[key], err_msg=key)

    # Check timing breakdown of Simulation.run() splits step, sync, and export cleanly.
    timing_run = sim_run.last_timing_breakdown
    assert timing_run is not None
    assert expected_keys <= set(timing_run)
    assert timing_run["steps"] == 50
    assert timing_run["export_wall_s"] >= 0.0
    assert timing_run["total_wall_s"] >= timing_run["export_wall_s"]
    assert timing_run["total_d2h_bytes"] == timing_run["advance_d2h_bytes"] + timing_run["export_d2h_bytes"]
    if backend == "warp-cpu":
        min_export_bytes = 5 * (state_run.electrons.count + state_run.ions.count) * 8 + 2 * sim_run.backend.node_count * 8
        assert timing_run["export_d2h_bytes"] == min_export_bytes
        assert timing_adv["advance_d2h_bytes"] > 0
        assert timing_run["sync_wall_s"] >= 0.0


def test_advance_zero_steps_and_spatial_neutrals_parity(channel_grid, channel_field, collision_set, xs_v2):
    config = _spatial_config(channel_grid, collision_set, series=25)
    sim_run = Simulation(config, channel_field, cross_sections=xs_v2, backend="warp-cpu", device="cpu")
    sim_adv = Simulation(config, channel_field, cross_sections=xs_v2, backend="warp-cpu", device="cpu")

    # Zero-step advance is a clean no-op with valid timing breakdown.
    assert sim_adv.advance(0) is None
    assert sim_adv.last_timing_breakdown is not None
    assert sim_adv.last_timing_breakdown["steps"] == 0
    assert sim_adv.last_timing_breakdown["export_wall_s"] == 0.0

    state_run = sim_run.run(50, accumulate_from_step=25)
    sim_adv.advance(50, accumulate_from_step=25)
    state_adv = sim_adv.export_state()
    _assert_states_bitwise_equal(state_adv, state_run)

    # Export bytes on spatial neutrals include live neutral particles + 13 cell arrays.
    timing_run = sim_run.last_timing_breakdown
    assert timing_run is not None
    n_neut = state_run.neutral_particles.particles.count
    n_cells = sim_run.backend.neutral_model.n_cells
    expected_export = (
        5 * (state_run.electrons.count + state_run.ions.count) * 8
        + 2 * sim_run.backend.node_count * 8
        + n_neut * (6 * 8 + 4)
        + 13 * n_cells * 8
    )
    assert timing_run["export_d2h_bytes"] == expected_export
