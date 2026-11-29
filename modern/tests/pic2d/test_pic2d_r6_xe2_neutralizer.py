"""R6 physics extensions: double-ionized xenon (Xe2+) and neutraliser plume gas source.

Verifies:
* Xe2+ species definition, fail-closed config validation, hash-verified Rejoub (2002)
  direct & Achenbach (1984) stepwise cross sections, strict zero below thresholds,
  Maxwellian Xe2+/Xe+ rate ratio (~0.3-2 % over T_e = 7-15 eV), analytic thrust factor
  (~ -1.46 % at f = 0.05), and optional Warp lookup parity;
* exact charge, kinetic-energy, and momentum conservation in ``apply_xe2_ionization_step``
  for direct (Xe -> Xe2+ + 2e-), stepwise (Xe+ -> Xe2+ + e-), and combined channels;
* neutraliser plume gas source: bitwise legacy identity when None or disabled (to_dict,
  plume density, cold-gas thrust, neutral ledger), positive finite monotonic decay away
  from orifice, exact flux scaling, hemispherical flux conservation, axial thrust
  projection, neutral ledger tracking, and fail-closed validation on bad inputs.
"""

from __future__ import annotations

from math import cos, exp, pi, radians, sqrt

import numpy as np
import pytest

from cft_revival.pic2d.mcc import CrossSectionProcess, XenonCrossSections
from cft_revival.pic2d.models import (
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EV_J,
    XENON_MASS_KG,
    ChannelGeometry,
    Grid2D,
    PIC2DValidationError,
    ParticleArrays,
)
from cft_revival.pic2d.neutrals import (
    NEUTRALIZER_FED_KEY,
    NEUTRAL_LEDGER_KEYS,
    NeutralInventory,
    NeutralInventoryConfig,
    NeutralState,
    NeutralizerGasConfig,
    cold_gas_thrust_n,
    feed_for_density,
    mean_thermal_speed_m_per_s,
    neutralizer_density_m3,
    plume_neutral_density_m3,
)
from cft_revival.pic2d.simulation import plume_neutral_shape
from cft_revival.pic2d.xe2_physics import (
    XE2_CROSS_SECTIONS_PAYLOAD_SHA256,
    XE2_DIRECT_THRESHOLD_EV,
    XE2_STEPWISE_THRESHOLD_EV,
    UniformXe2SigmaTable,
    Xe2PlusConfig,
    XenonDoubleIonCrossSections,
    apply_xe2_ionization_step,
    maxwellian_rate_coefficient_m3_per_s,
    warp_available,
    warp_lookup_xe2_sigma,
    xe2_current_thrust_summary,
    xe2_thrust_factor,
    xenon_double_ion_species,
)

PLUME_GEOMETRY = ChannelGeometry(
    bore_radius_m=2.0e-3,
    z_min_m=0.0,
    z_max_m=24.0e-3,
    cone_start_z_m=18.0e-3,
    exit_radius_m=3.0e-3,
    plume_radius_m=12.0e-3,
    plume_length_m=24.0e-3,
    body_dielectric_radius_m=4.0e-3,
)
EXIT_AREA = pi * 3.0e-3**2
CHANNEL_VOLUME = 3.43e-7


def _electron_speed(energy_ev: float) -> float:
    return sqrt(2.0 * energy_ev * EV_J / ELECTRON_MASS_KG)


def _total_kinetic_energy_j(
    electrons: ParticleArrays,
    xe_plus: ParticleArrays,
    xe2: ParticleArrays,
    weight: float,
) -> float:
    return weight * (
        0.5 * ELECTRON_MASS_KG * float(np.sum(electrons.speed_squared()))
        + 0.5 * XENON_MASS_KG * float(np.sum(xe_plus.speed_squared()))
        + 0.5 * XENON_MASS_KG * float(np.sum(xe2.speed_squared()))
    )


def _total_momentum_kg_m_s(
    electrons: ParticleArrays,
    xe_plus: ParticleArrays,
    xe2: ParticleArrays,
    weight: float,
) -> tuple[float, float, float]:
    pr = weight * (
        ELECTRON_MASS_KG * float(np.sum(electrons.vr_m_per_s))
        + XENON_MASS_KG * float(np.sum(xe_plus.vr_m_per_s))
        + XENON_MASS_KG * float(np.sum(xe2.vr_m_per_s))
    )
    pt = weight * (
        ELECTRON_MASS_KG * float(np.sum(electrons.vt_m_per_s))
        + XENON_MASS_KG * float(np.sum(xe_plus.vt_m_per_s))
        + XENON_MASS_KG * float(np.sum(xe2.vt_m_per_s))
    )
    pz = weight * (
        ELECTRON_MASS_KG * float(np.sum(electrons.vz_m_per_s))
        + XENON_MASS_KG * float(np.sum(xe_plus.vz_m_per_s))
        + XENON_MASS_KG * float(np.sum(xe2.vz_m_per_s))
    )
    return pr, pt, pz


def _total_charge_c(
    electrons: ParticleArrays,
    xe_plus: ParticleArrays,
    xe2: ParticleArrays,
    weight: float,
) -> float:
    return weight * ELEMENTARY_CHARGE_C * (-electrons.count + xe_plus.count + 2 * xe2.count)


# ---------------------------------------------------------------------------
# Part 1: Xe2+ species, config, cross sections, rates, thrust factor
# ---------------------------------------------------------------------------


def test_xe2_species_and_config_validation():
    sp = xenon_double_ion_species(1.0e6)
    assert sp.name == "Xe2+"
    assert sp.charge_c == pytest.approx(2.0 * ELEMENTARY_CHARGE_C)
    assert sp.mass_kg == pytest.approx(XENON_MASS_KG)
    assert sp.macro_weight == pytest.approx(1.0e6)
    assert sp.charge_to_mass == pytest.approx(2.0 * ELEMENTARY_CHARGE_C / XENON_MASS_KG)

    with pytest.raises(PIC2DValidationError):
        xenon_double_ion_species(0.0)
    with pytest.raises(PIC2DValidationError):
        xenon_double_ion_species(-10.0)

    cfg = Xe2PlusConfig()
    assert cfg.enabled is False
    assert cfg.include_direct_double is True
    assert cfg.include_stepwise_xe_plus is True
    assert cfg.direct_threshold_ev == pytest.approx(33.34)
    assert cfg.stepwise_threshold_ev == pytest.approx(21.21)
    assert cfg.to_dict()["direct_threshold_ev"] == pytest.approx(33.34)
    assert cfg.to_dict()["stepwise_threshold_ev"] == pytest.approx(21.21)

    # Fail-closed validation cases
    with pytest.raises(PIC2DValidationError):
        Xe2PlusConfig(enabled=True, include_direct_double=False, include_stepwise_xe_plus=False)
    with pytest.raises(PIC2DValidationError):
        Xe2PlusConfig(direct_threshold_ev=20.0, stepwise_threshold_ev=21.21)
    with pytest.raises(PIC2DValidationError):
        Xe2PlusConfig(direct_threshold_ev=float("nan"))
    with pytest.raises(PIC2DValidationError):
        Xe2PlusConfig(stepwise_threshold_ev=-1.0)
    with pytest.raises(PIC2DValidationError):
        Xe2PlusConfig(enabled=1)  # type: ignore[arg-type]
    with pytest.raises(PIC2DValidationError):
        Xe2PlusConfig(energy_step_ev=0.0)
    with pytest.raises(PIC2DValidationError):
        Xe2PlusConfig(energy_max_ev=50.0)


def test_xe2_cross_sections_thresholds_peaks_and_hash_verification():
    xs = XenonDoubleIonCrossSections.default()
    assert xs.payload_sha256 == XE2_CROSS_SECTIONS_PAYLOAD_SHA256
    assert len(xs.payload_sha256) == 64

    # Tampered SHA-256 must fail closed
    with pytest.raises(PIC2DValidationError, match="SHA-256 mismatch"):
        XenonDoubleIonCrossSections(
            direct=xs.direct,
            stepwise=xs.stepwise,
            provenance=xs.provenance,
            payload_sha256="0" * 64,
        )

    # Thresholds: strictly 0 below threshold on both raw and uniform tables (including inside threshold bin!)
    table = xs.build_uniform_table(energy_step_ev=0.05, energy_max_ev=2000.0)
    below_direct = np.array([0.0, 10.0, 21.21, 33.0, 33.33, 33.3399])
    assert np.all(xs.direct_sigma_m2(below_direct) == 0.0)
    assert np.all(table.direct_sigma_m2(below_direct) == 0.0)

    below_stepwise = np.array([0.0, 5.0, 15.0, 21.0, 21.20, 21.2099])
    assert np.all(xs.stepwise_sigma_m2(below_stepwise) == 0.0)
    assert np.all(table.stepwise_sigma_m2(below_stepwise) == 0.0)

    # Peak magnitudes and positions match Rejoub (2002) and Achenbach (1984)
    grid = np.linspace(0.0, 2000.0, 40001)
    s_dir = table.direct_sigma_m2(grid)
    peak_dir_val = float(np.max(s_dir))
    peak_dir_e = float(grid[int(np.argmax(s_dir))])
    assert 110.0 <= peak_dir_e <= 130.0
    assert 0.50e-20 <= peak_dir_val <= 0.60e-20

    s_step = table.stepwise_sigma_m2(grid)
    peak_step_val = float(np.max(s_step))
    peak_step_e = float(grid[int(np.argmax(s_step))])
    assert 65.0 <= peak_step_e <= 105.0
    assert 3.0e-20 <= peak_step_val <= 3.8e-20

    # Uniform table matches raw cross sections and has a deterministic hash
    probe = np.array([25.0, 40.0, 80.0, 120.0, 300.0, 1000.0])
    np.testing.assert_allclose(table.direct_sigma_m2(probe), xs.direct_sigma_m2(probe), rtol=1e-4, atol=1e-25)
    np.testing.assert_allclose(table.stepwise_sigma_m2(probe), xs.stepwise_sigma_m2(probe), rtol=1e-4, atol=1e-25)
    assert table.sha256() == xs.build_uniform_table(energy_step_ev=0.05, energy_max_ev=2000.0).sha256()

    # Custom process validation (direct threshold must exceed stepwise)
    bad_direct = CrossSectionProcess("d", "ionization", 20.0, np.array([20.0, 100.0]), np.array([0.0, 1e-21]), "test")
    with pytest.raises(PIC2DValidationError):
        XenonDoubleIonCrossSections.from_processes(bad_direct, xs.stepwise)


def test_xe2_maxwellian_rate_ratio_and_thrust_factor():
    xs_xe2 = XenonDoubleIonCrossSections.default()
    xs_biagi = XenonCrossSections.from_file()
    single_iz = xs_biagi.processes[-1]

    ratios: dict[float, float] = {}
    for te in (7.0, 10.0, 15.0):
        k_single = maxwellian_rate_coefficient_m3_per_s(single_iz.at, single_iz.threshold_ev, te)
        k_direct = xs_xe2.rate_coefficient_m3_per_s(te, "direct")
        k_step = xs_xe2.rate_coefficient_m3_per_s(te, "stepwise")
        ratio = k_direct / k_single
        ratios[te] = ratio
        assert k_direct > 0.0
        assert k_step > k_direct  # lower threshold (21.21 eV) and larger peak cross section

    # Audit §4.e3 / §9: ~0.3% at 7 eV, ~0.9% at 10 eV, ~2.0% at 15 eV
    assert 0.002 <= ratios[7.0] <= 0.005
    assert 0.006 <= ratios[10.0] <= 0.013
    assert 0.015 <= ratios[15.0] <= 0.025
    assert ratios[7.0] < ratios[10.0] < ratios[15.0]

    # Analytic thrust factor: (1 - f + f / sqrt(2))
    assert xe2_thrust_factor(0.0) == pytest.approx(1.0)
    assert xe2_thrust_factor(1.0) == pytest.approx(1.0 / sqrt(2.0))
    f05 = xe2_thrust_factor(0.05)
    assert f05 == pytest.approx(1.0 - 0.05 + 0.05 / sqrt(2.0), rel=1e-12)
    assert (f05 - 1.0) == pytest.approx(-0.01464466, rel=1e-4)  # ~ -1.46% (~ -1.5% in audit)

    summary = xe2_current_thrust_summary(0.95, 0.05)
    assert summary["i_xe2_fraction"] == pytest.approx(0.05)
    assert summary["thrust_factor"] == pytest.approx(f05)
    assert summary["relative_thrust_change"] == pytest.approx(f05 - 1.0)
    assert summary["effective_charge_state"] == pytest.approx(1.0 / (0.95 + 0.025))

    for bad in (-0.01, 1.01, float("nan"), float("inf"), True):
        with pytest.raises(PIC2DValidationError):
            xe2_thrust_factor(bad)  # type: ignore[arg-type]


@pytest.mark.skipif(not warp_available(), reason="warp package unavailable")
def test_warp_lookup_matches_cpu_table_exactly():
    table = XenonDoubleIonCrossSections.default().build_uniform_table()
    energies = np.array([0.0, 10.0, 21.209, 21.21, 25.3, 33.339, 33.34, 50.0, 120.0, 500.0, 2500.0])
    cpu_vals = table.lookup(energies)
    wp_vals = warp_lookup_xe2_sigma(energies, table, device="cpu")
    np.testing.assert_allclose(wp_vals, cpu_vals, rtol=1e-14, atol=0.0)


# ---------------------------------------------------------------------------
# Part 2: CPU operator apply_xe2_ionization_step conservation & rate accuracy
# ---------------------------------------------------------------------------


def test_xe2_operator_disabled_is_noop():
    xs = XenonDoubleIonCrossSections.default()
    cfg = Xe2PlusConfig(enabled=False)
    v = _electron_speed(120.0)
    electrons = ParticleArrays(np.array([1e-3]), np.array([1e-2]), np.array([v]), np.array([0.0]), np.array([0.0]))
    xe_plus = ParticleArrays(np.array([1e-3]), np.array([1e-2]), np.array([1e3]), np.array([0.0]), np.array([2e3]))
    xe2 = ParticleArrays.empty()
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)
    res = apply_xe2_ionization_step(
        electrons, xe_plus, xe2, 1e-9, cfg, xs, rng1,
        neutral_density_per_m3=1e21, xe_plus_density_per_m3=1e20,
    )
    assert res.tally.candidates == 0 and res.tally.direct_events == 0 and res.tally.stepwise_events == 0
    assert res.new_electrons.count == 0 and res.new_xe2_ions.count == 0
    np.testing.assert_array_equal(res.electrons.vr_m_per_s, electrons.vr_m_per_s)
    # RNG must not have been touched
    assert rng1.random() == rng2.random()


def test_xe2_direct_channel_conservation_and_rate():
    xs = XenonDoubleIonCrossSections.default()
    table = xs.build_uniform_table()
    cfg = Xe2PlusConfig(enabled=True, include_direct_double=True, include_stepwise_xe_plus=False)
    weight = 2.5e5

    # Below threshold: zero direct events
    n_low = 10_000
    v_low = _electron_speed(30.0)
    e_low = ParticleArrays(np.full(n_low, 1e-3), np.full(n_low, 1e-2), np.full(n_low, v_low), np.zeros(n_low), np.zeros(n_low))
    res_low = apply_xe2_ionization_step(
        e_low, ParticleArrays.empty(), ParticleArrays.empty(), 1e-9, cfg, table, np.random.default_rng(7),
        neutral_density_per_m3=1e21, macro_weight=weight,
    )
    assert res_low.tally.direct_events == 0
    assert res_low.xe2_ions.count == 0

    # Above threshold (120 eV peak): check rate + exact charge, energy, and momentum ledgers
    n = 100_000
    e_ev = 120.0
    v = _electron_speed(e_ev)
    electrons = ParticleArrays(
        np.full(n, 1.5e-3), np.full(n, 1.2e-2),
        np.full(n, 0.6 * v), np.full(n, 0.0), np.full(n, 0.8 * v),
    )
    xe_plus = ParticleArrays.empty()
    xe2 = ParticleArrays.empty()
    n_g = 1.0e21
    dt = 2.0e-10
    res = apply_xe2_ionization_step(
        electrons, xe_plus, xe2, dt, cfg, table, np.random.default_rng(11),
        neutral_density_per_m3=n_g, neutral_temperature_k=400.0, macro_weight=weight,
    )
    n_dir = res.tally.direct_events
    assert n_dir > 200
    assert res.tally.stepwise_events == 0
    assert res.new_electrons.count == 2 * n_dir
    assert res.new_xe2_ions.count == n_dir
    assert res.electrons.count == n + 2 * n_dir
    assert res.xe2_ions.count == n_dir

    # Statistical rate check: E[n_dir] = n * (1 - exp(-n_g * sigma_dir * v * dt))
    sigma_120 = float(table.direct_sigma_m2(e_ev))
    p_expected = 1.0 - exp(-n_g * sigma_120 * v * dt)
    expected = n * p_expected
    assert abs(n_dir - expected) <= 5.0 * sqrt(expected)

    # Exact charge conservation
    q_before = _total_charge_c(electrons, xe_plus, xe2, weight)
    q_after = _total_charge_c(res.electrons, res.xe_plus_ions, res.xe2_ions, weight)
    assert q_after == pytest.approx(q_before, abs=1e-30)
    assert res.tally.delta_charge_c == 0.0

    # Exact energy conservation: K_after - K_before == born_ion_ke_j - W * n_dir * 33.34 eV
    ke_before = _total_kinetic_energy_j(electrons, xe_plus, xe2, weight)
    ke_after = _total_kinetic_energy_j(res.electrons, res.xe_plus_ions, res.xe2_ions, weight)
    expected_loss = weight * n_dir * XE2_DIRECT_THRESHOLD_EV * EV_J
    assert res.tally.inelastic_energy_loss_j == pytest.approx(expected_loss, rel=1e-14)
    assert (ke_after - ke_before) == pytest.approx(res.tally.born_ion_ke_j - expected_loss, rel=1e-12)
    assert res.tally.delta_ke_kinetic_j == pytest.approx(res.tally.born_ion_ke_j - expected_loss, rel=1e-12)

    # Exact momentum ledger conservation in all 3 cylindrical velocity components
    p_before = _total_momentum_kg_m_s(electrons, xe_plus, xe2, weight)
    p_after = _total_momentum_kg_m_s(res.electrons, res.xe_plus_ions, res.xe2_ions, weight)
    assert (p_after[0] - p_before[0]) == pytest.approx(res.tally.pr_collisions_kg_m_s + res.tally.pr_born_ions_kg_m_s, rel=1e-12, abs=1e-24)
    assert (p_after[1] - p_before[1]) == pytest.approx(res.tally.pt_collisions_kg_m_s + res.tally.pt_born_ions_kg_m_s, rel=1e-12, abs=1e-24)
    assert (p_after[2] - p_before[2]) == pytest.approx(res.tally.pz_collisions_kg_m_s + res.tally.pz_born_ions_kg_m_s, rel=1e-12, abs=1e-24)


def test_xe2_stepwise_channel_conservation_velocity_preservation_and_rate():
    xs = XenonDoubleIonCrossSections.default()
    table = xs.build_uniform_table()
    cfg = Xe2PlusConfig(enabled=True, include_direct_double=False, include_stepwise_xe_plus=True)
    weight = 1.5e5

    rng = np.random.default_rng(19)
    n_e = 50_000
    n_i = 20_000
    e_ev = 80.0
    v = _electron_speed(e_ev)
    electrons = ParticleArrays(
        rng.uniform(0.0, 2e-3, n_e), rng.uniform(0.0, 20e-3, n_e),
        np.full(n_e, 0.0), np.full(n_e, 0.0), np.full(n_e, v),
    )
    xe_plus = ParticleArrays(
        rng.uniform(0.0, 2e-3, n_i), rng.uniform(0.0, 20e-3, n_i),
        rng.normal(0.0, 500.0, n_i), rng.normal(0.0, 500.0, n_i), rng.normal(1.5e4, 500.0, n_i),
    )
    xe2_init = ParticleArrays(
        np.array([1e-3]), np.array([1e-2]), np.array([100.0]), np.array([-50.0]), np.array([2.0e4])
    )
    n_xe_plus = 5.0e20
    dt = 1.0e-10

    res = apply_xe2_ionization_step(
        electrons, xe_plus, xe2_init, dt, cfg, table, np.random.default_rng(23),
        xe_plus_density_per_m3=n_xe_plus, macro_weight=weight,
    )
    n_step = res.tally.stepwise_events
    assert n_step > 200
    assert res.tally.direct_events == 0
    assert res.tally.stepwise_unmatched == 0
    assert res.new_electrons.count == n_step
    assert res.new_xe2_ions.count == n_step
    assert res.xe_plus_ions.count == n_i - n_step
    assert res.xe2_ions.count == xe2_init.count + n_step

    # Promoted ions preserve exact position and velocity bitwise
    idx = res.promoted_xe_plus_indices
    assert idx.size == n_step
    assert np.unique(idx).size == n_step
    np.testing.assert_array_equal(res.new_xe2_ions.r_m, xe_plus.r_m[idx])
    np.testing.assert_array_equal(res.new_xe2_ions.z_m, xe_plus.z_m[idx])
    np.testing.assert_array_equal(res.new_xe2_ions.vr_m_per_s, xe_plus.vr_m_per_s[idx])
    np.testing.assert_array_equal(res.new_xe2_ions.vt_m_per_s, xe_plus.vt_m_per_s[idx])
    np.testing.assert_array_equal(res.new_xe2_ions.vz_m_per_s, xe_plus.vz_m_per_s[idx])

    # Ion kinetic energy and ion momentum are identically conserved across promotion
    ke_ions_before = 0.5 * XENON_MASS_KG * (float(np.sum(xe_plus.speed_squared())) + float(np.sum(xe2_init.speed_squared())))
    ke_ions_after = 0.5 * XENON_MASS_KG * (float(np.sum(res.xe_plus_ions.speed_squared())) + float(np.sum(res.xe2_ions.speed_squared())))
    assert ke_ions_after == pytest.approx(ke_ions_before, rel=1e-14)
    pz_ions_before = XENON_MASS_KG * (float(np.sum(xe_plus.vz_m_per_s)) + float(np.sum(xe2_init.vz_m_per_s)))
    pz_ions_after = XENON_MASS_KG * (float(np.sum(res.xe_plus_ions.vz_m_per_s)) + float(np.sum(res.xe2_ions.vz_m_per_s)))
    assert pz_ions_after == pytest.approx(pz_ions_before, rel=1e-14)

    # Statistical rate check
    sigma_80 = float(table.stepwise_sigma_m2(e_ev))
    expected = n_e * (1.0 - exp(-n_xe_plus * sigma_80 * v * dt))
    assert abs(n_step - expected) <= 5.0 * sqrt(expected)

    # Exact total charge, kinetic energy, and momentum conservation
    assert _total_charge_c(res.electrons, res.xe_plus_ions, res.xe2_ions, weight) == pytest.approx(
        _total_charge_c(electrons, xe_plus, xe2_init, weight), abs=1e-30
    )
    assert res.tally.delta_charge_c == 0.0
    assert res.tally.born_ion_ke_j == 0.0
    expected_loss = weight * n_step * XE2_STEPWISE_THRESHOLD_EV * EV_J
    ke_before = _total_kinetic_energy_j(electrons, xe_plus, xe2_init, weight)
    ke_after = _total_kinetic_energy_j(res.electrons, res.xe_plus_ions, res.xe2_ions, weight)
    assert (ke_after - ke_before) == pytest.approx(-expected_loss, rel=1e-12)
    p_before = _total_momentum_kg_m_s(electrons, xe_plus, xe2_init, weight)
    p_after = _total_momentum_kg_m_s(res.electrons, res.xe_plus_ions, res.xe2_ions, weight)
    assert (p_after[0] - p_before[0]) == pytest.approx(res.tally.pr_collisions_kg_m_s, rel=1e-12, abs=1e-22)
    assert (p_after[1] - p_before[1]) == pytest.approx(res.tally.pt_collisions_kg_m_s, rel=1e-12, abs=1e-22)
    assert (p_after[2] - p_before[2]) == pytest.approx(res.tally.pz_collisions_kg_m_s, rel=1e-12, abs=1e-22)


def test_xe2_combined_channels_cell_local_and_fail_closed():
    xs = XenonDoubleIonCrossSections.default()
    cfg = Xe2PlusConfig(enabled=True, include_direct_double=True, include_stepwise_xe_plus=True)
    grid = Grid2D(ChannelGeometry(2.0e-3, 0.0, 24.0e-3, 18.0e-3, 3.0e-3), 6, 48)
    v = _electron_speed(100.0)
    n_e = 5_000
    # Place electrons and a small Xe+ pool in the same cell (r=0.5 mm, z=5.0 mm) to exercise pool exhaustion too
    electrons = ParticleArrays(
        np.full(n_e, 0.5e-3), np.full(n_e, 5.0e-3), np.full(n_e, v), np.zeros(n_e), np.zeros(n_e)
    )
    xe_plus = ParticleArrays(
        np.full(15, 0.5e-3), np.full(15, 5.0e-3), np.zeros(15), np.zeros(15), np.full(15, 1.0e4)
    )
    weight = 1.0e5
    res = apply_xe2_ionization_step(
        electrons, xe_plus, ParticleArrays.empty(), 1.0e-9, cfg, xs, np.random.default_rng(31),
        neutral_density_per_m3=5.0e20, xe_plus_density_per_m3=5.0e20, macro_weight=weight, grid=grid,
    )
    assert res.tally.direct_events > 0
    assert res.tally.stepwise_events == 15
    assert res.tally.stepwise_unmatched > 0
    assert res.xe_plus_ions.count == 0
    assert res.tally.delta_charge_c == 0.0
    ke_before = _total_kinetic_energy_j(electrons, xe_plus, ParticleArrays.empty(), weight)
    ke_after = _total_kinetic_energy_j(res.electrons, res.xe_plus_ions, res.xe2_ions, weight)
    assert (ke_after - ke_before) == pytest.approx(res.tally.born_ion_ke_j - res.tally.inelastic_energy_loss_j, rel=1e-12)

    # Fail-closed checks: density > ceiling, non-positive dt_s, negative density
    with pytest.raises(PIC2DValidationError, match="ceiling"):
        apply_xe2_ionization_step(
            electrons, xe_plus, ParticleArrays.empty(), 1e-10, cfg, xs, np.random.default_rng(1),
            neutral_density_per_m3=2e20, neutral_density_ceiling_per_m3=1e20,
        )
    with pytest.raises(PIC2DValidationError):
        apply_xe2_ionization_step(
            electrons, xe_plus, ParticleArrays.empty(), 0.0, cfg, xs, np.random.default_rng(1),
            neutral_density_per_m3=1e20,
        )
    with pytest.raises(PIC2DValidationError):
        apply_xe2_ionization_step(
            electrons, xe_plus, ParticleArrays.empty(), 1e-10, cfg, xs, np.random.default_rng(1),
            neutral_density_per_m3=-1.0,
        )


# ---------------------------------------------------------------------------
# Part 3: Neutralizer Plume Gas Source (neutrals.py)
# ---------------------------------------------------------------------------


def test_neutralizer_disabled_or_none_is_bitwise_identical_to_legacy():
    feed = feed_for_density(5.0e19, EXIT_AREA, 300.0)
    cfg_none = NeutralInventoryConfig(feed, 3.0e-8)
    cfg_off = NeutralInventoryConfig(
        feed,
        3.0e-8,
        neutralizer_gas=NeutralizerGasConfig(
            enabled=False,
            mass_flow_kg_per_s=1.0e-9,
            orifice_r_m=6.0e-3,
            orifice_z_m=28.0e-3,
        ),
    )

    # CRITICAL INVARIANT: neutralizer_gas must NOT appear in to_dict() when None or disabled
    assert "neutralizer_gas" not in cfg_none.to_dict()
    assert "neutralizer_gas" not in cfg_off.to_dict()
    assert cfg_none.to_dict() == cfg_off.to_dict()

    inv_none = NeutralInventory(
        cfg_none, ceiling_density_per_m3=5.0e19, exit_area_m2=EXIT_AREA, temperature_k=300.0, volume_m3=CHANNEL_VOLUME
    )
    inv_off = NeutralInventory(
        cfg_off, ceiling_density_per_m3=5.0e19, exit_area_m2=EXIT_AREA, temperature_k=300.0, volume_m3=CHANNEL_VOLUME
    )
    assert inv_none.to_dict() == inv_off.to_dict()
    assert "neutralizer_gas" not in inv_off.to_dict()
    assert "neutralizer_feed_atoms_per_s" not in inv_off.to_dict()

    # Advance is bitwise identical and ledger carries only legacy keys
    st0 = NeutralState.initial(5.0e19)
    adv_none = inv_none.advance(st0, 0.3 * feed, 3.0e-10)
    adv_off = inv_off.advance(st0, 0.3 * feed, 3.0e-10)
    assert adv_none.state.density_per_m3 == adv_off.state.density_per_m3
    assert adv_none.state.ledger == adv_off.state.ledger
    assert tuple(adv_off.state.ledger.keys()) == NEUTRAL_LEDGER_KEYS
    assert NEUTRALIZER_FED_KEY not in adv_off.state.ledger

    # Plume density is bitwise identical to legacy channel_density * plume_neutral_shape
    r = np.linspace(0.0, PLUME_GEOMETRY.plume_radius_m, 25)[:, None]
    z = np.linspace(0.0, PLUME_GEOMETRY.domain_z_max_m, 49)[None, :]
    n_ch = 3.2e19
    legacy = n_ch * plume_neutral_shape(PLUME_GEOMETRY, r, z)
    got_none = plume_neutral_density_m3(PLUME_GEOMETRY, n_ch, r, z, neutralizer_gas=None)
    got_off = plume_neutral_density_m3(PLUME_GEOMETRY, n_ch, r, z, neutralizer_gas=cfg_off.neutralizer_gas)
    np.testing.assert_array_equal(got_none, legacy)
    np.testing.assert_array_equal(got_off, legacy)

    # Cold-gas thrust is bitwise identical to legacy formula
    effusion_rate = 4.0e16
    v_bar = mean_thermal_speed_m_per_s(300.0)
    legacy_thrust = effusion_rate * XENON_MASS_KG * (pi / 4.0) * v_bar
    assert cold_gas_thrust_n(effusion_rate, 300.0, neutralizer_gas=None) == legacy_thrust
    assert cold_gas_thrust_n(effusion_rate, 300.0, neutralizer_gas=cfg_off.neutralizer_gas) == legacy_thrust


def test_neutralizer_enabled_density_monotonicity_scaling_and_flux():
    # 15% of typical ~0.019 mg/s anode flow -> ~2.8e-9 kg/s
    mdot = 2.8e-9
    # Radially inward neutraliser at r = 8 mm, z = 28 mm (in plume, z_exit = 24 mm)
    neut_radial = NeutralizerGasConfig(
        enabled=True,
        mass_flow_kg_per_s=mdot,
        orifice_r_m=8.0e-3,
        orifice_z_m=28.0e-3,
        temperature_k=500.0,
        orifice_radius_m=1.0e-3,
        plume_axis_angle_deg=90.0,
    )
    n_cap = neut_radial.orifice_density_per_m3()
    q_neut = mdot / XENON_MASS_KG
    v_bar = mean_thermal_speed_m_per_s(500.0)
    assert n_cap == pytest.approx(q_neut / (0.25 * pi * 1.0e-3**2 * v_bar), rel=1e-12)

    # Along inward radial axis from orifice (r = 8 mm) toward beam axis (r = 0): positive, finite, strictly decaying
    r_line = np.array([8.0e-3, 7.5e-3, 6.0e-3, 4.0e-3, 2.0e-3, 0.0])
    z_line = np.full_like(r_line, 28.0e-3)
    dens = neutralizer_density_m3(neut_radial, r_line, z_line, z_exit_m=PLUME_GEOMETRY.z_max_m)
    assert np.all(np.isfinite(dens))
    assert np.all(dens > 0.0)
    assert np.all(dens <= n_cap)
    assert np.all(np.diff(dens) < 0.0)  # strictly monotonic decay away from orifice

    # Behind the orifice plane (r > orifice_r_m for inward-pointing 90 deg cone) -> 0
    behind = neutralizer_density_m3(neut_radial, np.array([8.5e-3, 10.0e-3]), np.array([28.0e-3, 28.0e-3]), z_exit_m=24.0e-3)
    np.testing.assert_array_equal(behind, np.zeros(2))

    # Upstream of exit plane (channel interior z < z_exit) -> 0
    in_channel = neutralizer_density_m3(neut_radial, np.array([1.0e-3, 2.0e-3]), np.array([10.0e-3, 23.9e-3]), z_exit_m=24.0e-3)
    np.testing.assert_array_equal(in_channel, np.zeros(2))

    # Exact linear scaling with mass_flow_kg_per_s
    neut_2x = NeutralizerGasConfig(
        enabled=True,
        mass_flow_kg_per_s=2.0 * mdot,
        orifice_r_m=8.0e-3,
        orifice_z_m=28.0e-3,
        temperature_k=500.0,
        orifice_radius_m=1.0e-3,
        plume_axis_angle_deg=90.0,
    )
    dens_2x = neutralizer_density_m3(neut_2x, r_line, z_line, z_exit_m=PLUME_GEOMETRY.z_max_m)
    np.testing.assert_allclose(dens_2x, 2.0 * dens, rtol=1e-14)

    # Far-field hemispherical flux integral recovers Q_neut (axially downstream cone, angle = 0 deg)
    neut_axial = NeutralizerGasConfig(
        enabled=True,
        mass_flow_kg_per_s=mdot,
        orifice_r_m=0.0,
        orifice_z_m=24.0e-3,
        temperature_k=500.0,
        orifice_radius_m=1.0e-3,
        plume_axis_angle_deg=0.0,
    )
    rho_far = 1.0  # 1 m >> r_0 = 1 mm
    theta = np.linspace(0.0, 0.5 * pi, 4001)
    r_hemi = rho_far * np.sin(theta)
    z_hemi = 24.0e-3 + rho_far * np.cos(theta)
    n_hemi = neutralizer_density_m3(neut_axial, r_hemi, z_hemi, z_exit_m=24.0e-3)
    v_eff = (3.0 * pi / 8.0) * v_bar
    flux_integral = float(np.trapezoid(n_hemi * v_eff * 2.0 * pi * rho_far**2 * np.sin(theta), theta))
    assert flux_integral == pytest.approx(q_neut, rel=1e-4)

    # Additive plume map strictly increases plume density in forward cone while keeping channel identical
    r_grid = np.linspace(0.0, PLUME_GEOMETRY.plume_radius_m, 25)[:, None]
    z_grid = np.linspace(0.0, PLUME_GEOMETRY.domain_z_max_m, 49)[None, :]
    n_base = plume_neutral_density_m3(PLUME_GEOMETRY, 3.0e19, r_grid, z_grid, neutralizer_gas=None)
    n_with = plume_neutral_density_m3(PLUME_GEOMETRY, 3.0e19, r_grid, z_grid, neutralizer_gas=neut_radial)
    channel_mask = z_grid < PLUME_GEOMETRY.z_max_m
    np.testing.assert_array_equal(n_with[:, channel_mask[0]], n_base[:, channel_mask[0]])
    assert np.all(n_with >= n_base)
    assert np.max(n_with - n_base) > 0.0


def test_neutralizer_cold_gas_thrust_projection_and_ledger_closure():
    mdot = 3.0e-9
    temp_k = 500.0
    v_bar = mean_thermal_speed_m_per_s(temp_k)

    for angle_deg in (0.0, 45.0, 60.0, 90.0, 180.0):
        cfg = NeutralizerGasConfig(
            enabled=True,
            mass_flow_kg_per_s=mdot,
            orifice_r_m=6.0e-3,
            orifice_z_m=26.0e-3,
            temperature_k=temp_k,
            plume_axis_angle_deg=angle_deg,
        )
        expected = mdot * v_bar * cos(radians(angle_deg))
        assert cfg.cold_gas_thrust_n() == pytest.approx(expected, rel=1e-14, abs=1e-24)

    # Total cold-gas thrust = anode effusion + neutralizer projection
    neut_45 = NeutralizerGasConfig(
        enabled=True,
        mass_flow_kg_per_s=mdot,
        orifice_r_m=6.0e-3,
        orifice_z_m=26.0e-3,
        temperature_k=temp_k,
        plume_axis_angle_deg=45.0,
    )
    effusion = 5.0e16
    t_anode = cold_gas_thrust_n(effusion, 300.0)
    t_total = cold_gas_thrust_n(effusion, 300.0, neutralizer_gas=neut_45)
    assert t_total == pytest.approx(t_anode + neut_45.cold_gas_thrust_n(), rel=1e-14)

    # NeutralInventory tracks neutralizer_fed in the ledger while preserving channel ODE closure
    feed = feed_for_density(5.0e19, EXIT_AREA, 300.0)
    inv_cfg = NeutralInventoryConfig(feed, 3.0e-8, neutralizer_gas=neut_45)
    assert inv_cfg.to_dict()["neutralizer_gas"] == neut_45.to_dict()

    inv = NeutralInventory(
        inv_cfg,
        ceiling_density_per_m3=5.0e19,
        exit_area_m2=EXIT_AREA,
        temperature_k=300.0,
        volume_m3=CHANNEL_VOLUME,
        z_exit_m=PLUME_GEOMETRY.z_max_m,
    )
    assert inv.to_dict()["neutralizer_feed_atoms_per_s"] == pytest.approx(mdot / XENON_MASS_KG)
    assert inv.to_dict()["neutralizer_cold_gas_thrust_n"] == pytest.approx(neut_45.cold_gas_thrust_n())
    assert inv.cold_gas_thrust_n(effusion) == pytest.approx(t_total)

    state = NeutralState.initial(5.0e19, neutralizer_gas=True)
    dt = 1.0e-8
    adv = inv.advance(state, 0.25 * feed, dt)
    assert abs(adv.ledger_residual_atoms) <= 1e-9 * CHANNEL_VOLUME * 5.0e19
    assert adv.neutralizer_feed_rate_per_s == pytest.approx(mdot / XENON_MASS_KG)
    assert adv.neutralizer_cold_gas_thrust_n == pytest.approx(neut_45.cold_gas_thrust_n())
    assert adv.state.ledger[NEUTRALIZER_FED_KEY] == pytest.approx((mdot / XENON_MASS_KG) * dt, rel=1e-14)

    # State array round-trip preserves neutralizer_fed unambiguously
    roundtrip = NeutralState.from_array(adv.state.to_array())
    assert roundtrip.density_per_m3 == adv.state.density_per_m3
    assert roundtrip.ledger[NEUTRALIZER_FED_KEY] == adv.state.ledger[NEUTRALIZER_FED_KEY]


def test_neutralizer_fail_closed_validation():
    # Enabled with zero or negative mass flow
    with pytest.raises(PIC2DValidationError):
        NeutralizerGasConfig(enabled=True, mass_flow_kg_per_s=0.0, orifice_r_m=5e-3, orifice_z_m=25e-3)
    with pytest.raises(PIC2DValidationError):
        NeutralizerGasConfig(enabled=True, mass_flow_kg_per_s=-1e-9, orifice_r_m=5e-3, orifice_z_m=25e-3)
    # Disabled with negative mass flow
    with pytest.raises(PIC2DValidationError):
        NeutralizerGasConfig(enabled=False, mass_flow_kg_per_s=-1e-9)
    # Bad orifice geometry, temperature, softening radius, angle, bool flag
    with pytest.raises(PIC2DValidationError):
        NeutralizerGasConfig(enabled=True, mass_flow_kg_per_s=1e-9, orifice_r_m=-1e-3, orifice_z_m=25e-3)
    with pytest.raises(PIC2DValidationError):
        NeutralizerGasConfig(enabled=True, mass_flow_kg_per_s=1e-9, orifice_r_m=5e-3, orifice_z_m=25e-3, temperature_k=0.0)
    with pytest.raises(PIC2DValidationError):
        NeutralizerGasConfig(enabled=True, mass_flow_kg_per_s=1e-9, orifice_r_m=5e-3, orifice_z_m=25e-3, orifice_radius_m=0.0)
    with pytest.raises(PIC2DValidationError):
        NeutralizerGasConfig(enabled=True, mass_flow_kg_per_s=1e-9, orifice_r_m=5e-3, orifice_z_m=25e-3, plume_axis_angle_deg=200.0)
    with pytest.raises(PIC2DValidationError):
        NeutralizerGasConfig(enabled=1, mass_flow_kg_per_s=1e-9)  # type: ignore[arg-type]
    with pytest.raises(PIC2DValidationError):
        NeutralizerGasConfig(enabled=True, mass_flow_kg_per_s=float("nan"), orifice_r_m=5e-3, orifice_z_m=25e-3)

    # Orifice upstream of exit plane (orifice_z_m < z_exit) must fail closed
    upstream = NeutralizerGasConfig(enabled=True, mass_flow_kg_per_s=1e-9, orifice_r_m=5e-3, orifice_z_m=20e-3)
    with pytest.raises(PIC2DValidationError, match="plume region"):
        upstream.validate_plume_location(24.0e-3)
    with pytest.raises(PIC2DValidationError, match="plume region"):
        neutralizer_density_m3(upstream, np.array([1e-3]), np.array([25e-3]), z_exit_m=24.0e-3)
    with pytest.raises(PIC2DValidationError, match="plume region"):
        plume_neutral_density_m3(PLUME_GEOMETRY, 3e19, np.array([1e-3]), np.array([25e-3]), neutralizer_gas=upstream)
    feed = feed_for_density(5.0e19, EXIT_AREA, 300.0)
    with pytest.raises(PIC2DValidationError, match="plume region"):
        NeutralInventory(
            NeutralInventoryConfig(feed, 3e-8, neutralizer_gas=upstream),
            ceiling_density_per_m3=5.0e19,
            exit_area_m2=EXIT_AREA,
            temperature_k=300.0,
            volume_m3=CHANNEL_VOLUME,
            z_exit_m=24.0e-3,
        )
