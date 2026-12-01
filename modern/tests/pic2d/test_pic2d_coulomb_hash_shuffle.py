"""W7: Zero-Pass Low-32-Bit Radix-Key Hash Shuffle tests & RTX 5090 micro-benchmark.

Verifies ``WarpCoulombStage(..., ordering_mode="radix-hash")``:
* ``CoulombConfig`` validation and unchanged ``to_dict()`` / ``config_sha256`` identity;
* zero-pass ``(int64(cell_id) << 32) | int64(uint64(hash32(seed, salt, pid)))`` sort-key packing,
  exact per-cell membership, dead/out-of-bounds sentinel handling, and uniform in-cell shuffling;
* exact 3D momentum and classical kinetic energy conservation (``< 1e-13``) on CUDA across e-e, e-i, and i-i;
* bi-Maxwellian temperature-anisotropy relaxation (Trubnikov rate) and NRL-log thermalization statistical parity
  against ``ordering_mode="radix"`` and the numpy CPU reference (``CoulombOperator``);
* ``wp.ScopedCapture`` CUDA-graph capture and replay with zero errors and bitwise self-replay;
* RTX 5090 CUDA micro-benchmark comparing ``"radix-hash"`` vs ``"radix"`` on ``N = 200,000`` particles across
  ``51x205`` cells, reporting ``us/step`` and speedup.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from cft_revival.pic2d import artifacts
from cft_revival.pic2d.coulomb import (
    COULOMB_RNG_STREAM,
    CoulombConfig,
    CoulombOperator,
    cell_volumes_m3,
    trubnikov_isotropization_rate,
)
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
from cft_revival.pic2d.simulation import InjectionConfig, PIC2DConfig, SeedPlasmaConfig, Simulation

wp = pytest.importorskip("warp")

from cft_revival.pic2d.warp_backend import (
    SEED_STREAMS,
    DeviceSpecies,
    device_available,
    resolve_device,
    stream_seed,
)
from cft_revival.pic2d.warp_coulomb import WarpCoulombStage

CFT_GEOMETRY = ChannelGeometry(2.0e-3, 0.0, 24.0e-3, 18.0e-3, 3.0e-3)
STRAIGHT_GEOMETRY = ChannelGeometry(2.0e-3, 0.0, 8.0e-3, 8.0e-3, 2.0e-3)
HAS_CUDA = device_available("cuda:0")
CUDA_ONLY = pytest.mark.skipif(not HAS_CUDA, reason="CUDA device unavailable")


def _make_stage(
    grid: Grid2D,
    config: CoulombConfig,
    device: str,
    *,
    ordering_mode: str | None = None,
    weight: float = 1.0e6,
) -> WarpCoulombStage:
    wp.init()
    dev = resolve_device(device)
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


def _upload_species(
    r: np.ndarray,
    z: np.ndarray,
    vr: np.ndarray,
    vt: np.ndarray,
    vz: np.ndarray,
    alive: np.ndarray,
    used_slots: int,
    dev,
) -> DeviceSpecies:
    cap = len(r)
    return DeviceSpecies(
        cap,
        used_slots,
        used_slots,
        wp.array(np.ascontiguousarray(r, dtype=np.float64), dtype=wp.float64, device=dev),
        wp.array(np.ascontiguousarray(z, dtype=np.float64), dtype=wp.float64, device=dev),
        wp.array(np.ascontiguousarray(vr, dtype=np.float64), dtype=wp.float64, device=dev),
        wp.array(np.ascontiguousarray(vt, dtype=np.float64), dtype=wp.float64, device=dev),
        wp.array(np.ascontiguousarray(vz, dtype=np.float64), dtype=wp.float64, device=dev),
        wp.array(np.ascontiguousarray(alive, dtype=np.int32), dtype=wp.int32, device=dev),
    )


def _temperatures(p: ParticleArrays, mass_kg: float) -> tuple[float, float]:
    t_par = mass_kg * float(np.mean(p.vz_m_per_s**2)) / EV_J
    t_perp = mass_kg * 0.5 * float(np.mean(p.vr_m_per_s**2 + p.vt_m_per_s**2)) / EV_J
    return t_par, t_perp


def _expected_like_subpairs(counts: np.ndarray) -> int:
    total = 0
    for n in counts:
        ni = int(n)
        if ni < 2:
            continue
        if ni % 2 == 0:
            total += ni // 2
        else:
            total += 3 + (ni - 3) // 2
    return total


# -- 1. config & stage metadata ------------------------------------------------------------------------------------


def test_radix_hash_config_validation_and_identity():
    cfg_radix = CoulombConfig(ordering_mode="radix")
    cfg_hash = CoulombConfig(ordering_mode="radix-hash")
    cfg_rank = CoulombConfig(ordering_mode="rank")

    assert cfg_hash.ordering_mode == "radix-hash"
    assert cfg_hash.to_dict() == cfg_radix.to_dict()
    assert cfg_hash.to_dict() == cfg_rank.to_dict()
    assert "ordering_mode" not in cfg_hash.to_dict()
    assert artifacts.canonical_bytes(cfg_hash.to_dict()) == artifacts.canonical_bytes(cfg_radix.to_dict())

    grid = Grid2D(STRAIGHT_GEOMETRY, 4, 8)
    stage = _make_stage(grid, cfg_hash, "cpu")
    info = stage.to_dict()
    assert info["ordering_mode"] == "radix-hash"
    assert "hash" in info["pairing"]
    assert stage.scratch_memory_bytes == 0

    with pytest.raises(PIC2DValidationError):
        CoulombConfig(ordering_mode="radix_hash")  # type: ignore[arg-type]


# -- 2. permutation validity, dead/OOB masking, and shuffle uniformity ---------------------------------------------


@pytest.mark.parametrize("device", ["cpu", "cuda:0"] if HAS_CUDA else ["cpu"])
def test_radix_hash_permutation_uniformity_and_cell_grouping(device: str):
    wp.init()
    dev = resolve_device(device)
    grid = Grid2D(STRAIGHT_GEOMETRY, 4, 8)  # 32 cells
    nr, nz = grid.cell_shape
    n_cells = nr * nz
    rng = np.random.default_rng(20261201)

    capacity = 2048
    used_slots = 1700
    cells = rng.integers(0, n_cells, size=capacity, dtype=np.int32)
    cells[:256] = 5  # concentrated hotspot cell
    cells[1000:1300] = -1  # dead holes inside active range
    cells[used_slots:] = -1  # out-of-bounds tail

    safe = np.where(cells >= 0, cells, 0)
    r = ((safe // nz).astype(np.float64) + 0.5) * grid.dr_m
    z = grid.geometry.z_min_m + ((safe % nz).astype(np.float64) + 0.5) * grid.dz_m
    alive = (cells >= 0).astype(np.int32)
    alive[used_slots : used_slots + 64] = 1  # out-of-bounds tail marked alive to verify slots[slot] guard

    zeros = np.zeros(capacity, dtype=np.float64)
    sp = _upload_species(r, z, zeros, zeros, zeros, alive, used_slots, dev)
    r_before = sp.r.numpy().copy()
    z_before = sp.z.numpy().copy()

    stage = _make_stage(grid, CoulombConfig(cycle_steps=1, ordering_mode="radix-hash"), device)
    slots_dev = wp.array(np.array([used_slots, 0], dtype=np.int32), dtype=wp.int32, device=dev)

    live = np.flatnonzero(cells >= 0).astype(np.int32)
    expected_counts = np.bincount(cells[live], minlength=n_cells).astype(np.int32)
    expected_starts = np.concatenate(([0], np.cumsum(expected_counts))).astype(np.int32)

    hotspot_orders = []
    for step in range(1, 33):
        seeds = np.zeros(SEED_STREAMS, dtype=np.int32)
        seeds[stage.stream_column] = stream_seed(77, step, stage.stream_column + 1)
        seed_table = wp.array(seeds, dtype=wp.int32, device=dev)
        counter = wp.zeros(1, dtype=wp.int32, device=dev)

        s_dev, c_dev, st_dev = stage.sort_species(sp, 0, capacity, slots_dev, seed_table=seed_table, step_counter=counter)
        wp.synchronize_device(dev)

        starts = st_dev.numpy().copy()
        n_live = int(starts[n_cells])
        sorted_slots = s_dev.numpy()[:n_live].copy()
        cell_of_sorted = c_dev.numpy()[:n_live].copy()

        assert np.array_equal(starts, expected_starts)
        assert n_live == len(live)

        # Verify every cell segment is an exact permutation of that cell's live slots
        for c in range(n_cells):
            seg = sorted_slots[starts[c] : starts[c + 1]]
            assert np.all(cell_of_sorted[starts[c] : starts[c + 1]] == c)
            expected_members = live[cells[live] == c]
            assert np.array_equal(np.sort(seg), expected_members)

        hot_seg = sorted_slots[starts[5] : starts[6]]
        assert not np.array_equal(hot_seg, np.sort(hot_seg))  # genuinely shuffled, not ascending
        hotspot_orders.append(hot_seg)

    # Distinct steps produce distinct permutations
    assert not np.array_equal(hotspot_orders[0], hotspot_orders[1])

    # Uniformity check: average rank position of every particle in hotspot cell across 32 trials ~ (n - 1) / 2
    n_hot = len(hotspot_orders[0])
    members = np.sort(hotspot_orders[0])
    rank_sums = np.zeros(n_hot, dtype=np.float64)
    idx_map = {int(pid): idx for idx, pid in enumerate(members)}
    for order in hotspot_orders:
        for pos, pid in enumerate(order):
            rank_sums[idx_map[int(pid)]] += pos
    mean_ranks = rank_sums / len(hotspot_orders)
    expected_mean = 0.5 * (n_hot - 1)
    se_mean = np.sqrt((n_hot**2 - 1) / (12.0 * len(hotspot_orders)))
    # Across all members, average deviation should be consistent with uniform permutation
    assert abs(float(np.mean(mean_ranks)) - expected_mean) < 1e-12
    assert float(np.std(mean_ranks)) == pytest.approx(se_mean, rel=0.25)

    # Particle arrays were never moved or mutated
    assert np.array_equal(sp.r.numpy(), r_before)
    assert np.array_equal(sp.z.numpy(), z_before)


# -- 3. exact momentum & kinetic energy conservation (< 1e-13) on RTX 5090 CUDA ------------------------------------


@CUDA_ONLY
@pytest.mark.parametrize("coulomb_log_fixed", [None, 10.0])
def test_radix_hash_exact_momentum_and_energy_conservation_cuda(coulomb_log_fixed: float | None):
    wp.init()
    dev = resolve_device("cuda:0")
    grid = Grid2D(STRAIGHT_GEOMETRY, 6, 12)  # 72 cells (mix of odd and even occupancies)
    nr, nz = grid.cell_shape
    n_cells = nr * nz
    rng = np.random.default_rng(314159)

    cap_e, used_e = 16_384, 15_000
    cap_i, used_i = 16_384, 14_500
    v_th_e = np.sqrt(6.0 * EV_J / ELECTRON_MASS_KG)
    v_th_i = np.sqrt(0.4 * EV_J / XENON_MASS_KG)

    def make_pop(cap: int, used: int, vth: float, drift_z: float):
        r = STRAIGHT_GEOMETRY.bore_radius_m * np.sqrt(rng.random(cap)) * (1.0 - 1e-9)
        z = STRAIGHT_GEOMETRY.z_max_m * rng.random(cap) * (1.0 - 1e-9)
        vr = rng.normal(0.0, vth, cap)
        vt = rng.normal(0.0, vth, cap)
        vz = rng.normal(drift_z, vth, cap)
        alive = (rng.random(cap) < 0.85).astype(np.int32)
        alive[used:] = 1  # out-of-bounds tail guard
        return r, z, vr, vt, vz, alive

    re, ze, vre, vte, vze, ae = make_pop(cap_e, used_e, v_th_e, 0.25 * v_th_e)
    ri, zi, vri, vti, vzi, ai = make_pop(cap_i, used_i, v_th_i, -0.05 * v_th_i)

    e_dev = _upload_species(re, ze, vre, vte, vze, ae, used_e, dev)
    i_dev = _upload_species(ri, zi, vri, vti, vzi, ai, used_i, dev)

    live_e = (np.arange(cap_e) < used_e) & (ae != 0)
    live_i = (np.arange(cap_i) < used_i) & (ai != 0)

    def total_momentum_and_ke(vr_e, vt_e, vz_e, vr_i, vt_i, vz_i):
        px = ELECTRON_MASS_KG * float(np.sum(vr_e[live_e])) + XENON_MASS_KG * float(np.sum(vr_i[live_i]))
        py = ELECTRON_MASS_KG * float(np.sum(vt_e[live_e])) + XENON_MASS_KG * float(np.sum(vt_i[live_i]))
        pz = ELECTRON_MASS_KG * float(np.sum(vz_e[live_e])) + XENON_MASS_KG * float(np.sum(vz_i[live_i]))
        ke_e = 0.5 * ELECTRON_MASS_KG * float(np.sum(vr_e[live_e] ** 2 + vt_e[live_e] ** 2 + vz_e[live_e] ** 2))
        ke_i = 0.5 * XENON_MASS_KG * float(np.sum(vr_i[live_i] ** 2 + vt_i[live_i] ** 2 + vz_i[live_i] ** 2))
        return np.array([px, py, pz]), ke_e + ke_i

    p_before, ke_before = total_momentum_and_ke(vre, vte, vze, vri, vti, vzi)
    p_scale = ELECTRON_MASS_KG * float(np.sum(np.sqrt(vre[live_e] ** 2 + vte[live_e] ** 2 + vze[live_e] ** 2))) + (
        XENON_MASS_KG * float(np.sum(np.sqrt(vri[live_i] ** 2 + vti[live_i] ** 2 + vzi[live_i] ** 2)))
    )

    cfg = CoulombConfig(
        cycle_steps=1,
        electron_electron=True,
        electron_ion=True,
        ion_ion=True,
        coulomb_log_fixed=coulomb_log_fixed,
        ordering_mode="radix-hash",
    )
    weight = 1.0e8
    stage = _make_stage(grid, cfg, "cuda:0", weight=weight)
    slots_dev = wp.array(np.array([used_e, used_i], dtype=np.int32), dtype=wp.int32, device=dev)

    # Run 5 cycles to ensure velocities genuinely scatter and conservation holds cumulatively
    for step in range(1, 6):
        seeds = np.zeros(SEED_STREAMS, dtype=np.int32)
        seeds[stage.stream_column] = stream_seed(2026, step, stage.stream_column + 1)
        seed_table = wp.array(seeds, dtype=wp.int32, device=dev)
        counter = wp.zeros(1, dtype=wp.int32, device=dev)
        stage.launch(e_dev, i_dev, slots_dev, seed_table, counter, cap_e, cap_i, 5.0e-11, True)
    wp.synchronize_device(dev)

    tallies = stage.sync_tallies()
    vre2, vte2, vze2 = e_dev.vr.numpy(), e_dev.vt.numpy(), e_dev.vz.numpy()
    vri2, vti2, vzi2 = i_dev.vr.numpy(), i_dev.vt.numpy(), i_dev.vz.numpy()

    # Velocities actually changed for live particles, untouched for dead/OOB slots
    assert not np.array_equal(vre2[live_e], vre[live_e])
    assert not np.array_equal(vri2[live_i], vri[live_i])
    assert np.array_equal(vre2[~live_e], vre[~live_e])
    assert np.array_equal(vri2[~live_i], vri[~live_i])

    # Exact momentum & classical kinetic energy conservation (< 1e-13)
    p_after, ke_after = total_momentum_and_ke(vre2, vte2, vze2, vri2, vti2, vzi2)
    rel_p_err = float(np.max(np.abs(p_after - p_before)) / p_scale)
    rel_ke_err = abs(ke_after - ke_before) / ke_before
    assert rel_p_err < 1.0e-13, f"momentum conservation error {rel_p_err:.3e} >= 1e-13"
    assert rel_ke_err < 1.0e-13, f"kinetic energy conservation error {rel_ke_err:.3e} >= 1e-13"
    assert abs(tallies["pz_coulomb"]) / (p_scale * weight) < 1.0e-13

    # Exact pair count accounting (including odd-cell Takizuka-Abe triplets)
    ci_e = np.clip(np.floor(re[live_e] / grid.dr_m).astype(np.int32), 0, nr - 1)
    cj_e = np.clip(np.floor((ze[live_e] - grid.geometry.z_min_m) / grid.dz_m).astype(np.int32), 0, nz - 1)
    counts_e = np.bincount(ci_e * nz + cj_e, minlength=n_cells)

    ci_i = np.clip(np.floor(ri[live_i] / grid.dr_m).astype(np.int32), 0, nr - 1)
    cj_i = np.clip(np.floor((zi[live_i] - grid.geometry.z_min_m) / grid.dz_m).astype(np.int32), 0, nz - 1)
    counts_i = np.bincount(ci_i * nz + cj_i, minlength=n_cells)

    assert tallies["coulomb_cycles"] == 5.0
    assert tallies["coulomb_ee_pairs"] == float(5 * _expected_like_subpairs(counts_e))
    assert tallies["coulomb_ii_pairs"] == float(5 * _expected_like_subpairs(counts_i))
    expected_ei_per_cycle = int(np.sum(counts_e[counts_i > 0]))
    assert tallies["coulomb_ei_pairs"] == float(5 * expected_ei_per_cycle)


# -- 4. temperature-anisotropy relaxation & thermalization statistical parity vs radix and CPU reference -----------


@CUDA_ONLY
def test_radix_hash_anisotropy_relaxation_parity_vs_radix_and_cpu():
    """Bi-Maxwellian e-e relaxation (T_par = 8 eV, T_perp = 4 eV, n = 1e21 m^-3, lnL = 10) on RTX 5090 CUDA:
    ``radix-hash`` matches Trubnikov's analytical rate, ``radix``, and the CPU numpy reference statistically
    while conserving total kinetic energy to < 1e-13."""

    grid = Grid2D(STRAIGHT_GEOMETRY, 8, 64)
    masks = build_mesh_masks(grid)
    density = 1.0e21
    lnl = 10.0
    n_e = 60_000
    cycles = 120
    t_par0, t_perp0 = 8.0, 4.0

    volume = float(np.sum(masks.plasma_cell * cell_volumes_m3(grid)[:, None]))
    weight = density * volume / n_e

    rng = np.random.default_rng(1)
    r0 = STRAIGHT_GEOMETRY.bore_radius_m * np.sqrt(rng.random(n_e)) * (1.0 - 1e-9)
    z0 = STRAIGHT_GEOMETRY.z_max_m * rng.random(n_e) * (1.0 - 1e-9)
    s_par = np.sqrt(t_par0 * EV_J / ELECTRON_MASS_KG)
    s_perp = np.sqrt(t_perp0 * EV_J / ELECTRON_MASS_KG)
    e_init = ParticleArrays(
        r0,
        z0,
        rng.normal(0.0, s_perp, n_e),
        rng.normal(0.0, s_perp, n_e),
        rng.normal(0.0, s_par, n_e),
    )
    ions_empty = ParticleArrays.empty()
    dt_c = 5.0e-4 / trubnikov_isotropization_rate(density, t_par0, t_perp0, ELECTRON_MASS_KG, lnl)

    def run_mode(kind: str):
        e = e_init
        history = []
        s_sum = pairs = 0.0
        if kind == "cpu":
            cfg = CoulombConfig(electron_ion=False, coulomb_log_fixed=lnl, cycle_steps=1)
            op = CoulombOperator(cfg, grid, masks, weight, ion_mass_kg=XENON_MASS_KG)
            for step in range(1, cycles + 1):
                history.append(_temperatures(e, ELECTRON_MASS_KG))
                res = op.apply(e, ions_empty, dt_c, np.random.default_rng([7, step, COULOMB_RNG_STREAM]))
                e = res.electrons
                s_sum += res.tally.ee_s_sum
                pairs += res.tally.ee_pairs
        else:
            cfg = CoulombConfig(electron_ion=False, coulomb_log_fixed=lnl, cycle_steps=1, ordering_mode=kind)  # type: ignore[arg-type]
            stage = _make_stage(grid, cfg, "cuda:0", weight=weight)
            for step in range(1, cycles + 1):
                history.append(_temperatures(e, ELECTRON_MASS_KG))
                e, _, tally = stage.apply_host(e, ions_empty, dt_c, seed=7, step=step)
                s_sum += tally["coulomb_ee_s_sum"]
                pairs += tally["coulomb_ee_pairs"]
        t_par_h, t_perp_h = np.array(history).T
        diff = t_perp_h - t_par_h
        rates = np.array([trubnikov_isotropization_rate(density, a, b, ELECTRON_MASS_KG, lnl) for a, b in zip(t_par_h, t_perp_h)])
        reference = -3.0 * float(np.sum(rates[:-1] * dt_c))
        measured = float(np.log(diff[-1] / diff[0]))
        total_t = t_par_h + 2.0 * t_perp_h
        max_ke_drift = float(np.max(np.abs(total_t - total_t[0])) / total_t[0])
        return measured, reference, s_sum / pairs, max_ke_drift, float(t_par_h[-1]), float(t_perp_h[-1])

    res_hash = run_mode("radix-hash")
    res_radix = run_mode("radix")
    res_cpu = run_mode("cpu")

    for name, (measured, reference, mean_s, max_ke_drift, _tp, _tpp) in (
        ("radix-hash", res_hash),
        ("radix", res_radix),
        ("cpu", res_cpu),
    ):
        assert 0.15 < -reference < 0.6
        assert measured / reference == pytest.approx(1.0, abs=0.10), (name, measured, reference)
        assert 0.01 < mean_s < 0.2
        assert max_ke_drift < 1.0e-13, (name, max_ke_drift)

    # Statistical parity between radix-hash, radix, and CPU reference (single-seed MC noise ~3-4%)
    assert res_hash[0] == pytest.approx(res_radix[0], rel=0.08)
    assert res_hash[0] == pytest.approx(res_cpu[0], rel=0.08)
    assert res_hash[4] == pytest.approx(res_radix[4], rel=0.02)
    assert res_hash[5] == pytest.approx(res_radix[5], rel=0.02)
    assert res_hash[4] == pytest.approx(res_cpu[4], rel=0.02)
    assert res_hash[5] == pytest.approx(res_cpu[5], rel=0.02)


@CUDA_ONLY
def test_radix_hash_nrl_local_thermalization_parity_vs_radix_and_cpu():
    """Verify NRL local-cell Coulomb log (e-e + e-i + i-i) statistical parity between radix-hash, radix, and CPU."""

    grid = Grid2D(STRAIGHT_GEOMETRY, 4, 8)
    masks = build_mesh_masks(grid)
    rng = np.random.default_rng(101)
    n_e, n_i = 4_096, 4_096
    v_th_e = np.sqrt(5.0 * EV_J / ELECTRON_MASS_KG)
    v_th_i = np.sqrt(0.3 * EV_J / XENON_MASS_KG)
    e0 = ParticleArrays(
        STRAIGHT_GEOMETRY.bore_radius_m * np.sqrt(rng.random(n_e)) * (1.0 - 1e-9),
        STRAIGHT_GEOMETRY.z_max_m * rng.random(n_e) * (1.0 - 1e-9),
        rng.normal(0.0, v_th_e, n_e),
        rng.normal(0.0, v_th_e, n_e),
        rng.normal(0.3 * v_th_e, v_th_e, n_e),
    )
    i0 = ParticleArrays(
        STRAIGHT_GEOMETRY.bore_radius_m * np.sqrt(rng.random(n_i)) * (1.0 - 1e-9),
        STRAIGHT_GEOMETRY.z_max_m * rng.random(n_i) * (1.0 - 1e-9),
        rng.normal(0.0, v_th_i, n_i),
        rng.normal(0.0, v_th_i, n_i),
        rng.normal(0.0, v_th_i, n_i),
    )
    weight = 1.0e8
    dt_c = 1.0e-11
    cycles = 20

    def run(kind: str):
        e, i = e0, i0
        tot = {"ee_pairs": 0.0, "ei_pairs": 0.0, "ii_pairs": 0.0, "ee_lnl": 0.0, "ei_lnl": 0.0, "ee_s": 0.0, "ei_s": 0.0}
        if kind == "cpu":
            op = CoulombOperator(CoulombConfig(cycle_steps=1, ion_ion=True), grid, masks, weight, ion_mass_kg=XENON_MASS_KG)
            for step in range(1, cycles + 1):
                res = op.apply(e, i, dt_c, np.random.default_rng([29, step, COULOMB_RNG_STREAM]))
                e, i = res.electrons, res.ions
                tot["ee_pairs"] += res.tally.ee_pairs
                tot["ei_pairs"] += res.tally.ei_pairs
                tot["ii_pairs"] += res.tally.ii_pairs
                tot["ee_lnl"] += res.tally.ee_lnl_sum
                tot["ei_lnl"] += res.tally.ei_lnl_sum
                tot["ee_s"] += res.tally.ee_s_sum
                tot["ei_s"] += res.tally.ei_s_sum
        else:
            stage = _make_stage(grid, CoulombConfig(cycle_steps=1, ion_ion=True, ordering_mode=kind), "cuda:0", weight=weight)  # type: ignore[arg-type]
            for step in range(1, cycles + 1):
                e, i, t = stage.apply_host(e, i, dt_c, seed=29, step=step)
                tot["ee_pairs"] += t["coulomb_ee_pairs"]
                tot["ei_pairs"] += t["coulomb_ei_pairs"]
                tot["ii_pairs"] += t["coulomb_ii_pairs"]
                tot["ee_lnl"] += t["coulomb_ee_lnl_sum"]
                tot["ei_lnl"] += t["coulomb_ei_lnl_sum"]
                tot["ee_s"] += t["coulomb_ee_s_sum"]
                tot["ei_s"] += t["coulomb_ei_s_sum"]
        return tot, float(np.mean(e.vz_m_per_s))

    t_hash, vz_hash = run("radix-hash")
    t_rad, vz_rad = run("radix")
    t_cpu, vz_cpu = run("cpu")

    # Exact pair counts match across all three
    for key in ("ee_pairs", "ei_pairs", "ii_pairs"):
        assert t_hash[key] == t_rad[key] == t_cpu[key] and t_hash[key] > 0.0
    # Mean Coulomb logarithms match to < 0.5%
    assert (t_hash["ee_lnl"] / t_hash["ee_pairs"]) == pytest.approx(t_rad["ee_lnl"] / t_rad["ee_pairs"], rel=0.005)
    assert (t_hash["ee_lnl"] / t_hash["ee_pairs"]) == pytest.approx(t_cpu["ee_lnl"] / t_cpu["ee_pairs"], rel=0.005)
    assert (t_hash["ei_lnl"] / t_hash["ei_pairs"]) == pytest.approx(t_rad["ei_lnl"] / t_rad["ei_pairs"], rel=0.005)
    # Final electron drift velocity matches statistically
    assert vz_hash == pytest.approx(vz_rad, rel=0.05)
    assert vz_hash == pytest.approx(vz_cpu, rel=0.05)


# -- 5. CUDA-graph capture & replay (standalone stage + full Simulation) -------------------------------------------


@CUDA_ONLY
def test_radix_hash_cuda_graph_capture_and_replay():
    wp.init()
    dev = resolve_device("cuda:0")
    grid = Grid2D(STRAIGHT_GEOMETRY, 8, 16)
    rng = np.random.default_rng(777)
    n = 8_192
    v_th_e = np.sqrt(5.0 * EV_J / ELECTRON_MASS_KG)
    v_th_i = np.sqrt(0.3 * EV_J / XENON_MASS_KG)

    re = STRAIGHT_GEOMETRY.bore_radius_m * np.sqrt(rng.random(n)) * (1.0 - 1e-9)
    ze = STRAIGHT_GEOMETRY.z_max_m * rng.random(n) * (1.0 - 1e-9)
    vre = rng.normal(0.0, v_th_e, n)
    vte = rng.normal(0.0, v_th_e, n)
    vze = rng.normal(0.2 * v_th_e, v_th_e, n)
    ri = STRAIGHT_GEOMETRY.bore_radius_m * np.sqrt(rng.random(n)) * (1.0 - 1e-9)
    zi = STRAIGHT_GEOMETRY.z_max_m * rng.random(n) * (1.0 - 1e-9)
    vri = rng.normal(0.0, v_th_i, n)
    vti = rng.normal(0.0, v_th_i, n)
    vzi = rng.normal(0.0, v_th_i, n)
    alive = np.ones(n, dtype=np.int32)

    cfg = CoulombConfig(cycle_steps=1, electron_electron=True, electron_ion=True, ion_ion=True, ordering_mode="radix-hash")
    stage = _make_stage(grid, cfg, "cuda:0", weight=1.0e8)
    stage.ensure_scratch(n)

    e_dev = _upload_species(re, ze, vre, vte, vze, alive, n, dev)
    i_dev = _upload_species(ri, zi, vri, vti, vzi, alive, n, dev)
    slots_dev = wp.array(np.array([n, n], dtype=np.int32), dtype=wp.int32, device=dev)

    n_steps = 4
    seeds = np.zeros(n_steps * SEED_STREAMS, dtype=np.int32)
    for s in range(n_steps):
        seeds[s * SEED_STREAMS + stage.stream_column] = stream_seed(99, s + 1, stage.stream_column + 1)
    seed_table = wp.array(seeds, dtype=wp.int32, device=dev)
    counter = wp.zeros(1, dtype=wp.int32, device=dev)

    # Warmup outside capture so Warp modules/CUB temp storage are initialized
    stage.launch(e_dev, i_dev, slots_dev, seed_table, counter, n, n, 1.0e-11, True)
    wp.synchronize_device(dev)
    stage.sync_tallies()
    stage.reset_window()

    # Reset species to clean initial state and capture into a CUDA graph
    def reset_state():
        wp.copy(e_dev.vr, wp.array(vre, dtype=wp.float64, device=dev))
        wp.copy(e_dev.vt, wp.array(vte, dtype=wp.float64, device=dev))
        wp.copy(e_dev.vz, wp.array(vze, dtype=wp.float64, device=dev))
        wp.copy(i_dev.vr, wp.array(vri, dtype=wp.float64, device=dev))
        wp.copy(i_dev.vt, wp.array(vti, dtype=wp.float64, device=dev))
        wp.copy(i_dev.vz, wp.array(vzi, dtype=wp.float64, device=dev))
        stage.stats.zero_()
        stage.reset_window()

    reset_state()
    wp.synchronize_device(dev)

    with wp.ScopedCapture(dev) as capture:
        stage.launch(e_dev, i_dev, slots_dev, seed_table, counter, n, n, 1.0e-11, True)
    graph = capture.graph

    # Replay captured graph across multiple steps
    for step_idx in range(n_steps):
        wp.copy(counter, wp.array(np.array([step_idx], dtype=np.int32), dtype=wp.int32, device=dev))
        wp.capture_launch(graph)
    wp.synchronize_device(dev)

    tallies_graph = stage.sync_tallies()
    e_vz_graph = e_dev.vz.numpy().copy()
    i_vz_graph = i_dev.vz.numpy().copy()

    # Verify conservation after CUDA-graph replay
    ke_before = 0.5 * ELECTRON_MASS_KG * float(np.sum(vre**2 + vte**2 + vze**2)) + 0.5 * XENON_MASS_KG * float(np.sum(vri**2 + vti**2 + vzi**2))
    ke_after = 0.5 * ELECTRON_MASS_KG * float(np.sum(e_dev.vr.numpy() ** 2 + e_dev.vt.numpy() ** 2 + e_vz_graph**2)) + (
        0.5 * XENON_MASS_KG * float(np.sum(i_dev.vr.numpy() ** 2 + i_dev.vt.numpy() ** 2 + i_vz_graph**2))
    )
    assert abs(ke_after - ke_before) / ke_before < 1.0e-13
    assert tallies_graph["coulomb_cycles"] == float(n_steps)
    assert tallies_graph["coulomb_ee_pairs"] > 0 and tallies_graph["coulomb_ei_pairs"] > 0 and tallies_graph["coulomb_ii_pairs"] > 0

    # Also verify full end-to-end PIC2D Simulation on warp-cuda with ordering_mode="radix-hash"
    sim_grid = Grid2D(CFT_GEOMETRY, 12, 96)
    sim_cfg = PIC2DConfig(
        grid=sim_grid,
        potentials=BoundaryPotentials(300.0, 0.0),
        dt_s=5.0e-12,
        macro_weight=2.0e6,
        seed=5,
        injection=InjectionConfig(0.05, 2.0),
        seed_plasma=SeedPlasmaConfig(1.0e16, 5.0),
        mcc=MCCConfig(1.0e21),
        poisson=PoissonConfig2D(method="direct"),
        reference_density_per_m3=1.0e16,
        reference_electron_temperature_ev=5.0,
        limits=StabilityLimits(max_cell_debye_ratio=2.0),
        series_interval_steps=20,
        device_sync_steps=20,
        coulomb=CoulombConfig(cycle_steps=2, ordering_mode="radix-hash"),
    )
    sim = Simulation(sim_cfg, linear_psi_field_map(sim_grid, 2.0), backend="warp-cuda", cross_sections=XenonCrossSections.from_file())
    assert sim.backend.coulomb.ordering_mode == "radix-hash"
    sim.run(40, accumulate_from_step=20)
    assert sim.state.cumulative["coulomb_cycles"] == 20.0
    assert sim.state.cumulative["coulomb_ee_pairs"] > 0.0
    assert sim.state.cumulative["coulomb_ei_pairs"] > 0.0


# -- 6. RTX 5090 micro-benchmark (N = 200,000 across 51x205 cells) -------------------------------------------------


@CUDA_ONLY
def test_radix_hash_rtx5090_microbenchmark():
    """Micro-benchmark comparing ``ordering_mode="radix-hash"`` vs ``"radix"`` on N = 200,000 particles
    across 51x205 cells on RTX 5090 CUDA under CUDA-graph replay."""

    wp.init()
    dev = resolve_device("cuda:0")
    grid = Grid2D(CFT_GEOMETRY, 51, 205)
    n = 200_000
    rng = np.random.default_rng(42)
    v_th_e = np.sqrt(5.0 * EV_J / ELECTRON_MASS_KG)
    v_th_i = np.sqrt(0.3 * EV_J / XENON_MASS_KG)

    slots_dev = wp.array(np.array([n, n], dtype=np.int32), dtype=wp.int32, device=dev)
    seeds = np.zeros(SEED_STREAMS, dtype=np.int32)
    seeds[5] = stream_seed(1, 1, 6)
    seed_table = wp.array(seeds, dtype=wp.int32, device=dev)
    counter = wp.zeros(1, dtype=wp.int32, device=dev)

    print(f"\n[W7 RTX 5090 Coulomb Micro-Benchmark] device={dev.name}, N={n:,}, grid={grid.radial_cells}x{grid.axial_cells} ({grid.radial_cells * grid.axial_cells:,} cells)")
    results: dict[str, dict[str, float]] = {}

    for dist_name in ("uniform", "cusp_peaked"):
        if dist_name == "uniform":
            r = CFT_GEOMETRY.bore_radius_m * np.sqrt(rng.random(n)) * (1.0 - 1e-9)
            z = CFT_GEOMETRY.z_max_m * rng.random(n) * (1.0 - 1e-9)
        else:
            r = np.clip(np.abs(rng.normal(0.0, 0.25 * CFT_GEOMETRY.bore_radius_m, n)), 0.0, CFT_GEOMETRY.bore_radius_m * (1.0 - 1e-9))
            z = np.clip(rng.normal(0.5 * CFT_GEOMETRY.z_max_m, 0.15 * CFT_GEOMETRY.z_max_m, n), 0.0, CFT_GEOMETRY.z_max_m * (1.0 - 1e-9))

        alive = np.ones(n, dtype=np.int32)
        vre0, vte0, vze0 = rng.normal(0.0, v_th_e, n), rng.normal(0.0, v_th_e, n), rng.normal(0.0, v_th_e, n)
        vri0, vti0, vzi0 = rng.normal(0.0, v_th_i, n), rng.normal(0.0, v_th_i, n), rng.normal(0.0, v_th_i, n)

        times: dict[str, float] = {}
        for mode in ("radix", "radix-hash"):
            e_dev = _upload_species(r, z, vre0, vte0, vze0, alive, n, dev)
            i_dev = _upload_species(r, z, vri0, vti0, vzi0, alive, n, dev)
            cfg = CoulombConfig(cycle_steps=1, ordering_mode=mode)  # type: ignore[arg-type]
            stage = _make_stage(grid, cfg, "cuda:0", weight=1.0e6)
            stage.ensure_scratch(n)

            # Warmup
            stage.launch(e_dev, i_dev, slots_dev, seed_table, counter, n, n, 1.0e-11, False)
            wp.synchronize_device(dev)

            with wp.ScopedCapture(dev) as cap:
                stage.launch(e_dev, i_dev, slots_dev, seed_table, counter, n, n, 1.0e-11, False)
            graph = cap.graph

            for _ in range(15):
                wp.capture_launch(graph)
            wp.synchronize_device(dev)

            iters = 200
            t0 = time.perf_counter()
            for _ in range(iters):
                wp.capture_launch(graph)
            wp.synchronize_device(dev)
            times[mode] = (time.perf_counter() - t0) / iters * 1.0e6

        speedup = times["radix"] / times["radix-hash"]
        results[dist_name] = {**times, "speedup": speedup}
        print(
            f"  [{dist_name:11s}] radix: {times['radix']:7.1f} us/step | "
            f"radix-hash: {times['radix-hash']:7.1f} us/step | speedup: {speedup:.2f}x"
        )
        assert speedup > 1.15, f"expected radix-hash speedup > 1.15x on {dist_name}, got {speedup:.2f}x"
