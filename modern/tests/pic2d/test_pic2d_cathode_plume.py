"""Unit and physics tests for the self-consistent hollow-cathode plume coupler (T3.6)."""

from __future__ import annotations

import json
from math import atan2, degrees, isclose, pi, sqrt

import numpy as np
import pytest

from cft_revival.pic2d.cathode_plume import (
    CathodePlumeConfig,
    CathodePlumeCoupler,
    CathodePlumeState,
    child_langmuir_perveance,
    coulomb_logarithm,
    double_layer_gap_m,
    plume_bridge_resistance_ohm,
    plume_cross_field_transport,
    richardson_dushman_current_a,
    solve_depressed_cubic_nonneg,
)
from cft_revival.pic2d.models import (
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EV_J,
    ChannelGeometry,
    Grid2D,
    PIC2DValidationError,
)
from cft_revival.pic2d.simulation import CathodeConfig

REQUIRED_TELEMETRY_KEYS = {
    "V_coupling_V",
    "V_plume_exit_V",
    "R_plume_ohm",
    "I_beam_A",
    "I_cathode_A",
    "net_spacecraft_current_A",
    "beam_utilization",
    "breathing_phase_lag_deg",
}


def test_depressed_cubic_solver_exactness() -> None:
    """Depressed cubic solver a*u^3 + b*u^2 = d hits machine precision."""
    assert solve_depressed_cubic_nonneg(10.0, 2.0, 0.0) == 0.0
    assert solve_depressed_cubic_nonneg(10.0, 2.0, -5.0) == 0.0
    for a, b, d in (
        (500.0, 15.0, 12.5),
        (1.5, 0.0, 8.0),
        (1.0e4, 0.2, 3.0),
        (0.5, 40.0, 100.0),
    ):
        u = solve_depressed_cubic_nonneg(a, b, d)
        assert u > 0.0
        residual = abs(a * u**3 + b * u**2 - d)
        assert residual < 1.0e-13 * max(d, 1.0)


def test_steady_state_current_balance_exact_equilibrium() -> None:
    """Current-regulated neutralizer converges to I_cathode == I_beam (< 1e-9) and exact bridge law."""
    cfg = CathodePlumeConfig(
        mode="current_regulated",
        v_keeper_v=10.0,
        plume_capacitance_f=2.0e-9,
    )
    # Start far from equilibrium (initial 5 mA vs target 25 mA)
    coupler = CathodePlumeCoupler(
        cfg,
        initial_beam_current_a=0.005,
        initial_n_e_m3=1.0e17,
        initial_t_e_ev=2.5,
        initial_b_plume_t=0.002,
    )
    i_beam_target = 0.025
    res = coupler.last_result
    for _ in range(400):
        res = coupler.step_coupling(
            dt_s=1.0e-7,
            i_beam_a=i_beam_target,
            n_e_m3=1.0e17,
            t_e_ev=2.5,
            b_plume_t=0.002,
        )

    assert abs(res.I_cathode_A - i_beam_target) < 1.0e-9
    assert abs(res.net_spacecraft_current_A) < 1.0e-9
    assert isclose(res.beam_utilization, 1.0, rel_tol=0.0, abs_tol=1.0e-9)

    # Exact potential bridge identity: V_c = V_keeper + V_sheath_orifice + I_e * R_plume
    expected_v_c = res.V_keeper_V + res.V_sheath_orifice_V + res.I_cathode_A * res.R_plume_ohm
    assert abs(res.V_coupling_V - expected_v_c) < 1.0e-12
    assert abs(res.V_plume_exit_V - (cfg.cathode_reference_v + res.V_coupling_V)) < 1.0e-12


def test_steady_state_current_balance_with_leak_current() -> None:
    """With non-zero leakage/channel-return current, I_cathode -> I_beam + I_leak."""
    cfg = CathodePlumeConfig(mode="current_regulated", plume_capacitance_f=2.0e-9)
    coupler = CathodePlumeCoupler(cfg, initial_beam_current_a=0.01)

    i_beam = 0.020
    i_leak = 0.005
    res = coupler.last_result
    for _ in range(400):
        res = coupler.step_coupling(
            dt_s=1.0e-7,
            i_beam_a=i_beam,
            i_leak_a=i_leak,
            n_e_m3=1.0e17,
            t_e_ev=2.5,
            b_plume_t=0.002,
        )

    assert abs(res.I_cathode_A - (i_beam + i_leak)) < 1.0e-9
    assert abs(res.net_spacecraft_current_A) < 1.0e-9
    assert isclose(res.beam_utilization, i_beam / (i_beam + i_leak), rel_tol=1.0e-9)

    # Explicit discharge current overrides beam_utilization denominator
    res_d = coupler.step_coupling(
        dt_s=1.0e-7,
        i_beam_a=i_beam,
        i_leak_a=i_leak,
        i_discharge_a=0.030,
        n_e_m3=1.0e17,
        t_e_ev=2.5,
        b_plume_t=0.002,
    )
    assert isclose(res_d.beam_utilization, i_beam / 0.030, rel_tol=1.0e-9)


def test_physical_coupling_voltage_range_micro_cft_and_hall_thruster() -> None:
    """Coupling voltage lies in the realistic 10-35 V window across micro-CFT and Hall scales."""
    # 1. Brandt et al. (2016) micro-CFT (~20 mA, 1.5 mm exit bore, side-external cathode)
    brandt_cfg = CathodePlumeConfig(
        v_keeper_v=10.0,
        cathode_r_m=0.00435,
        cathode_z_m=0.0155,
        exit_r_m=0.0015,
        exit_z_m=0.014,
        orifice_radius_m=5.0e-4,
    )
    brandt_coupler = CathodePlumeCoupler(
        brandt_cfg,
        initial_beam_current_a=0.020,
        initial_n_e_m3=1.0e17,
        initial_t_e_ev=2.5,
        initial_b_plume_t=0.002,
    )
    assert 10.0 <= brandt_coupler.last_result.V_coupling_V <= 35.0

    # 2. P2 4-cusp divergent micro-CFT (~50 mA, 3 mm exit radius, side-external cathode)
    p2_cfg = CathodePlumeConfig(
        v_keeper_v=10.5,
        cathode_r_m=0.0097,
        cathode_z_m=0.02675,
        exit_r_m=0.003,
        exit_z_m=0.024,
        orifice_radius_m=6.0e-4,
    )
    p2_coupler = CathodePlumeCoupler(
        p2_cfg,
        initial_beam_current_a=0.050,
        initial_n_e_m3=2.0e17,
        initial_t_e_ev=3.0,
        initial_b_plume_t=0.002,
    )
    assert 10.0 <= p2_coupler.last_result.V_coupling_V <= 35.0

    # 3. SPT-100 class 1.35 kW Hall thruster (3.5 A beam, 50 mm outer exit, 42.5 mm mean radius)
    hall_cfg = CathodePlumeConfig(
        v_keeper_v=12.0,
        cathode_r_m=0.070,
        cathode_z_m=0.045,
        exit_r_m=0.050,
        exit_z_m=0.025,
        beam_center_r_m=0.0425,
        orifice_radius_m=1.5e-3,
    )
    hall_coupler = CathodePlumeCoupler(
        hall_cfg,
        initial_beam_current_a=3.5,
        initial_n_e_m3=5.0e17,
        initial_t_e_ev=3.0,
        initial_b_plume_t=0.003,
    )
    assert 10.0 <= hall_coupler.last_result.V_coupling_V <= 35.0


def test_monotonic_dependence_on_b_plume_and_cathode_offsets() -> None:
    """V_coupling and R_plume increase strictly monotonically with B_plume, radial offset, and axial offset."""
    base_cfg = CathodePlumeConfig(v_coupling_max_v=500.0)

    # 1. Monotonic increase with fringing magnetic field B_plume
    b_values = [0.0, 0.0005, 0.001, 0.002, 0.005, 0.010, 0.020]
    v_by_b: list[float] = []
    r_by_b: list[float] = []
    for b_t in b_values:
        st = CathodePlumeCoupler.equilibrium_state(
            base_cfg, i_beam_a=0.020, n_e_m3=1.0e17, t_e_ev=2.5, b_plume_t=b_t
        )
        v_by_b.append(st.v_coupling_v)
        r_by_b.append(st.r_plume_ohm)
    assert all(r_by_b[i] < r_by_b[i + 1] for i in range(len(b_values) - 1))
    assert all(v_by_b[i] < v_by_b[i + 1] for i in range(len(b_values) - 1))

    # 2. Monotonic increase with cathode radial offset r_c
    r_offsets = [0.0020, 0.0030, 0.00435, 0.0060, 0.0090, 0.0120]
    v_by_r: list[float] = []
    for r_c in r_offsets:
        cfg_r = CathodePlumeConfig(cathode_r_m=r_c, v_coupling_max_v=500.0)
        st = CathodePlumeCoupler.equilibrium_state(
            cfg_r, i_beam_a=0.020, n_e_m3=1.0e17, t_e_ev=2.5, b_plume_t=0.002
        )
        v_by_r.append(st.v_coupling_v)
    assert all(v_by_r[i] < v_by_r[i + 1] for i in range(len(r_offsets) - 1))

    # 3. Monotonic increase with cathode axial offset (z_c - z_exit)
    dz_offsets = [0.0005, 0.0015, 0.0030, 0.0060, 0.0100]
    v_by_z: list[float] = []
    for dz in dz_offsets:
        cfg_z = CathodePlumeConfig(
            cathode_z_m=base_cfg.exit_z_m + dz, v_coupling_max_v=500.0
        )
        st = CathodePlumeCoupler.equilibrium_state(
            cfg_z, i_beam_a=0.020, n_e_m3=1.0e17, t_e_ev=2.5, b_plume_t=0.002
        )
        v_by_z.append(st.v_coupling_v)
    assert all(v_by_z[i] < v_by_z[i + 1] for i in range(len(dz_offsets) - 1))

    # 4. Vector magnetic field orientation: cross-field resistance >> parallel resistance
    dr, dz = base_cfg.bridge_vector_rz_m
    norm = sqrt(dr * dr + dz * dz)
    b_mag = 0.005
    b_parallel = (b_mag * dr / norm, b_mag * dz / norm)
    b_perp = (-b_mag * dz / norm, b_mag * dr / norm)
    r_par, _ = plume_bridge_resistance_ohm(
        base_cfg, 1.0e17, 2.5, b_mag, b_vec_rz_t=b_parallel
    )
    r_perp, _ = plume_bridge_resistance_ohm(
        base_cfg, 1.0e17, 2.5, b_mag, b_vec_rz_t=b_perp
    )
    assert r_perp > 5.0 * r_par


def test_capacitive_rc_relaxation_prevents_instantaneous_jump_and_is_l_stable() -> None:
    """Capacitive RC relaxation smooths step changes in I_beam and stays L-stable for stiff dt."""
    cfg = CathodePlumeConfig(plume_capacitance_f=2.0e-9)
    coupler = CathodePlumeCoupler(
        cfg,
        initial_beam_current_a=0.015,
        initial_n_e_m3=1.0e17,
        initial_t_e_ev=2.5,
        initial_b_plume_t=0.002,
    )
    v0 = coupler.last_result.V_coupling_V
    target_eq = CathodePlumeCoupler.equilibrium_state(
        cfg, i_beam_a=0.035, n_e_m3=1.0e17, t_e_ev=2.5, b_plume_t=0.002
    )
    v_eq = target_eq.v_coupling_v
    assert v_eq > v0 + 5.0

    # Tiny timestep dt << tau_c must NOT cause an instantaneous jump to v_eq
    dt_small = 1.0e-9  # 1 ns << tau_c (~1.1 us)
    res1 = coupler.step_coupling(
        dt_s=dt_small,
        i_beam_a=0.035,
        n_e_m3=1.0e17,
        t_e_ev=2.5,
        b_plume_t=0.002,
    )
    dv_first = res1.V_coupling_V - v0
    assert 0.0 < dv_first < 0.05 * (v_eq - v0)

    # Stiff large timestep dt >> tau_c must remain L-stable (monotone approach, zero overshoot)
    coupler_stiff = CathodePlumeCoupler(
        cfg,
        initial_beam_current_a=0.015,
        initial_n_e_m3=1.0e17,
        initial_t_e_ev=2.5,
        initial_b_plume_t=0.002,
    )
    res_stiff = coupler_stiff.step_coupling(
        dt_s=1.0e-4,  # ~100 * tau_c
        i_beam_a=0.035,
        n_e_m3=1.0e17,
        t_e_ev=2.5,
        b_plume_t=0.002,
    )
    assert v0 < res_stiff.V_coupling_V <= v_eq + 1.0e-9
    assert abs(res_stiff.V_coupling_V - v_eq) < 0.1 * (v_eq - v0)


@pytest.mark.parametrize("freq_hz", [50.0e3, 100.0e3, 200.0e3])
def test_breathing_mode_oscillation_stability_50_to_200_khz(freq_hz: float) -> None:
    """Breathing-mode modulation (50-200 kHz) remains bounded, smooth, and matches RC phase lag."""
    cfg = CathodePlumeConfig(
        mode="current_regulated",
        plume_capacitance_f=2.0e-9,
        history_window=512,
    )
    i0 = 0.020
    mod_amp = 0.5 * i0
    coupler = CathodePlumeCoupler(
        cfg,
        initial_beam_current_a=i0,
        initial_n_e_m3=1.0e17,
        initial_t_e_ev=2.5,
        initial_b_plume_t=0.002,
    )

    period_s = 1.0 / freq_hz
    steps_per_cycle = 80
    dt_s = period_s / steps_per_cycle
    n_cycles = 6
    v_trace: list[float] = []
    i_cath_trace: list[float] = []
    res = coupler.last_result

    for step_idx in range(1, n_cycles * steps_per_cycle + 1):
        t = step_idx * dt_s
        i_beam_t = i0 + mod_amp * np.sin(2.0 * pi * freq_hz * t)
        res = coupler.step_coupling(
            dt_s=dt_s,
            i_beam_a=float(i_beam_t),
            n_e_m3=1.0e17,
            t_e_ev=2.5,
            b_plume_t=0.002,
        )
        assert np.isfinite(res.V_coupling_V)
        assert np.isfinite(res.I_cathode_A)
        assert 5.0 < res.V_coupling_V < 60.0
        assert res.I_cathode_A > 0.0
        if step_idx > (n_cycles - 2) * steps_per_cycle:
            v_trace.append(res.V_coupling_V)
            i_cath_trace.append(res.I_cathode_A)

    # Measured phase lag should be positive, < 90 deg, and close to analytical atan(2*pi*f*tau_eff)
    expected_lag_deg = degrees(atan2(2.0 * pi * freq_hz * res.tau_eff_s, 1.0))
    assert 0.0 < res.breathing_phase_lag_deg < 90.0
    assert abs(res.breathing_phase_lag_deg - expected_lag_deg) < 5.0

    # Peak-to-peak oscillations stay bounded and non-degenerate
    assert max(v_trace) > min(v_trace) + 0.5
    assert max(i_cath_trace) <= i0 + mod_amp + 1.0e-6


def test_breathing_mode_phase_lag_and_attenuation_increase_with_frequency() -> None:
    """Higher breathing frequency yields larger RC phase lag and stronger amplitude attenuation."""
    lags: list[float] = []
    v_pp: list[float] = []
    for freq_hz in (50.0e3, 100.0e3, 200.0e3):
        cfg = CathodePlumeConfig(plume_capacitance_f=2.0e-9, history_window=512)
        i0 = 0.020
        coupler = CathodePlumeCoupler(
            cfg,
            initial_beam_current_a=i0,
            initial_n_e_m3=1.0e17,
            initial_t_e_ev=2.5,
            initial_b_plume_t=0.002,
        )
        steps_per_cycle = 80
        dt_s = (1.0 / freq_hz) / steps_per_cycle
        last_cycle_v: list[float] = []
        res = coupler.last_result
        for k in range(1, 5 * steps_per_cycle + 1):
            t = k * dt_s
            i_beam = i0 * (1.0 + 0.4 * np.sin(2.0 * pi * freq_hz * t))
            res = coupler.step_coupling(
                dt_s=dt_s,
                i_beam_a=float(i_beam),
                n_e_m3=1.0e17,
                t_e_ev=2.5,
                b_plume_t=0.002,
            )
            if k > 4 * steps_per_cycle:
                last_cycle_v.append(res.V_coupling_V)
        lags.append(res.breathing_phase_lag_deg)
        v_pp.append(max(last_cycle_v) - min(last_cycle_v))

    assert lags[0] < lags[1] < lags[2]
    assert v_pp[0] > v_pp[1] > v_pp[2]


def test_fixed_emitter_mode_space_charge_and_thermionic_regimes() -> None:
    """Fixed-emitter mode captures both Child-Langmuir space-charge limit and Richardson-Dushman saturation."""
    # 1. Hot emitter (1850 K): I_RD >> I_beam -> self-consistent floating equilibrium matches I_beam
    hot_cfg = CathodePlumeConfig(
        mode="fixed_emitter",
        emitter_temperature_k=1850.0,
        work_function_ev=2.66,
        emitter_area_m2=1.5e-5,
    )
    hot_coupler = CathodePlumeCoupler(
        hot_cfg,
        initial_beam_current_a=0.020,
        initial_n_e_m3=1.0e17,
        initial_t_e_ev=2.5,
        initial_b_plume_t=0.002,
    )
    res_hot = hot_coupler.step_coupling(
        dt_s=1.0e-7, i_beam_a=0.020, n_e_m3=1.0e17, t_e_ev=2.5, b_plume_t=0.002
    )
    assert not res_hot.emission_limited
    assert abs(res_hot.I_cathode_A - 0.020) < 1.0e-9
    assert res_hot.I_richardson_A > res_hot.I_cathode_A

    # 2. Cold emitter (1500 K): I_RD < I_beam -> emission-starved spacecraft charging
    cold_cfg = CathodePlumeConfig(
        mode="fixed_emitter",
        emitter_temperature_k=1500.0,
        work_function_ev=2.66,
        emitter_area_m2=1.5e-5,
        v_coupling_max_v=80.0,
    )
    i_rd_cold = richardson_dushman_current_a(1500.0, 2.66, 1.5e-5, include_schottky=False)
    assert i_rd_cold < 0.020

    cold_coupler = CathodePlumeCoupler(
        cold_cfg,
        initial_beam_current_a=0.001,
        initial_n_e_m3=1.0e17,
        initial_t_e_ev=2.5,
        initial_b_plume_t=0.002,
    )
    res_cold = cold_coupler.last_result
    for _ in range(100):
        res_cold = cold_coupler.step_coupling(
            dt_s=5.0e-7, i_beam_a=0.020, n_e_m3=1.0e17, t_e_ev=2.5, b_plume_t=0.002
        )
    assert res_cold.emission_limited
    assert res_cold.I_cathode_A < 0.020
    assert abs(res_cold.I_cathode_A - res_cold.I_richardson_A) < 1.0e-9
    assert res_cold.net_spacecraft_current_A > 0.0
    assert isclose(res_cold.V_coupling_V, cold_cfg.v_coupling_max_v, rel_tol=1.0e-6)

    # 3. Prescribed phi_plume_v sweep: current rises with phi_plume then saturates at I_RD
    sweep_cfg = CathodePlumeConfig(
        mode="fixed_emitter",
        emitter_temperature_k=1600.0,
        plume_capacitance_f=0.0,
        include_schottky=False,
    )
    sweep_coupler = CathodePlumeCoupler(sweep_cfg)
    currents = []
    for phi_v in (12.0, 16.0, 22.0, 35.0, 80.0, 150.0):
        r = sweep_coupler.step_coupling(
            dt_s=1.0e-7,
            i_beam_a=0.020,
            phi_plume_v=phi_v,
            n_e_m3=1.0e17,
            t_e_ev=2.5,
            b_plume_t=0.002,
        )
        currents.append(r.I_cathode_A)
    assert currents[0] == 0.0
    assert currents[1] < currents[2] < currents[3]
    i_rd_1600 = richardson_dushman_current_a(1600.0, 2.66, 1.5e-5, include_schottky=False)
    assert isclose(currents[-1], i_rd_1600, rel_tol=1.0e-9)

    # 4. Schottky field enhancement increases thermionic current
    i_no_sch = richardson_dushman_current_a(
        1750.0, 2.66, 1.5e-5, electric_field_v_per_m=1.0e6, include_schottky=False
    )
    i_with_sch = richardson_dushman_current_a(
        1750.0, 2.66, 1.5e-5, electric_field_v_per_m=1.0e6, include_schottky=True
    )
    assert i_with_sch > i_no_sch


def test_plume_boundary_potential_profile_and_electron_injection_distribution() -> None:
    """Boundary potential is spatially resolved (non-flat) and electrons carry Maxwellian + E_drift."""
    cfg = CathodePlumeConfig(
        v_keeper_v=10.0,
        cathode_r_m=0.00435,
        cathode_z_m=0.0155,
        exit_r_m=0.0015,
        exit_z_m=0.014,
        cathode_electron_temp_ev=2.0,
    )
    coupler = CathodePlumeCoupler(
        cfg,
        initial_beam_current_a=0.025,
        initial_n_e_m3=1.0e17,
        initial_t_e_ev=2.5,
        initial_b_plume_t=0.002,
    )
    v_exit = coupler.last_result.V_plume_exit_V
    assert v_exit > 10.0

    # 1D radial profile at exit plane (without cathode well -> exact peak at r=0)
    r_1d = np.linspace(0.0, 0.008, 65)
    phi_1d = coupler.plume_boundary_potential(r_1d, include_cathode_well=False)
    assert phi_1d.shape == r_1d.shape
    assert isclose(float(phi_1d[0]), v_exit, rel_tol=1.0e-12)
    assert float(phi_1d[-1]) < float(phi_1d[0]) - 5.0
    assert np.all(np.diff(phi_1d) <= 1.0e-12)
    assert np.all(phi_1d >= cfg.far_field_potential_v - 1.0e-12)

    # 2D plume meshgrid with localized cathode well
    z_1d = np.linspace(cfg.exit_z_m, cfg.exit_z_m + 0.008, 41)
    phi_2d_no_well = coupler.plume_boundary_potential(
        r_1d[:, None], z_1d[None, :], include_cathode_well=False
    )
    phi_2d_well = coupler.plume_boundary_potential(
        r_1d[:, None], z_1d[None, :], include_cathode_well=True
    )
    assert phi_2d_well.shape == (r_1d.size, z_1d.size)
    # Axial decay along axis r=0
    assert phi_2d_no_well[0, 0] > phi_2d_no_well[0, -1]
    # Cathode well lowers potential relative to unperturbed plume around (r_c, z_c)
    ir_c = int(np.argmin(np.abs(r_1d - cfg.cathode_r_m)))
    iz_c = int(np.argmin(np.abs(z_1d - cfg.cathode_z_m)))
    assert phi_2d_well[ir_c, iz_c] <= phi_2d_no_well[ir_c, iz_c]

    # Electron injection distribution: Maxwellian + orifice drift energy E_drift = e * V_double_layer
    inj = coupler.injection_distribution_params()
    assert isclose(inj["e_drift_ev"], coupler.last_result.V_double_layer_V, rel_tol=1.0e-12)
    assert inj["v_drift_m_per_s"] > 0.0
    u_r, u_z = inj["drift_direction_rz"]
    assert u_r < 0.0 and u_z < 0.0  # Directed from side-external cathode toward exit core

    rng = np.random.default_rng(42)
    n_samples = 40_000
    parts = coupler.sample_injected_electrons(n_samples, rng=rng)
    assert parts.count == n_samples
    mean_v_proj = float(np.mean(parts.vr_m_per_s * u_r + parts.vz_m_per_s * u_z))
    assert isclose(mean_v_proj, inj["v_drift_m_per_s"], rel_tol=0.03)

    ke_ev = (
        0.5
        * ELECTRON_MASS_KG
        * (parts.vr_m_per_s**2 + parts.vt_m_per_s**2 + parts.vz_m_per_s**2)
        / EV_J
    )
    assert isclose(float(np.mean(ke_ev)), inj["mean_kinetic_energy_ev"], rel_tol=0.03)

    # Zero count returns empty ParticleArrays
    assert coupler.sample_injected_electrons(0, rng=rng).count == 0


def test_pic2d_adapters_and_required_telemetry_keys() -> None:
    """Adapter hooks integrate cleanly with ChannelGeometry, Grid2D, CathodeConfig, and telemetry."""
    geom = ChannelGeometry(
        bore_radius_m=0.0015,
        z_min_m=0.0,
        z_max_m=0.014,
        cone_start_z_m=0.014,
        exit_radius_m=0.0015,
        plume_radius_m=0.0051,
        plume_length_m=0.0065,
        body_dielectric_radius_m=0.0025,
    )
    grid = Grid2D(geom, radial_cells=51, axial_cells=205)
    cathode_cfg = CathodeConfig(
        r_inner_m=0.0038,
        r_outer_m=0.0049,
        z_start_m=0.0145,
        z_end_m=0.0165,
        electron_temperature_ev=2.0,
        current_a=0.08,
    )
    plume_cfg = CathodePlumeConfig.from_cathode_and_geometry(cathode_cfg, geom)
    assert isclose(plume_cfg.cathode_r_m, 0.00435, rel_tol=1.0e-12)
    assert isclose(plume_cfg.cathode_z_m, 0.0155, rel_tol=1.0e-12)
    assert isclose(plume_cfg.exit_r_m, 0.0015, rel_tol=1.0e-12)
    assert isclose(plume_cfg.exit_z_m, 0.014, rel_tol=1.0e-12)

    coupler = CathodePlumeCoupler(plume_cfg)
    diag = {
        "n_e_per_m3": np.full(grid.node_shape, 1.2e17, dtype=np.float64),
        "t_e_ev": np.full(grid.node_shape, 2.8, dtype=np.float64),
        "phi_v": np.full(grid.node_shape, 20.0, dtype=np.float64),
    }
    b_r = np.full(grid.node_shape, 0.0012, dtype=np.float64)
    b_z = np.full(grid.node_shape, 0.0016, dtype=np.float64)
    extracted = coupler.extract_pic2d_plume_inputs(grid, diag, b_r_t=b_r, b_z_t=b_z)
    assert isclose(extracted["n_e_m3"], 1.2e17, rel_tol=1.0e-12)
    assert isclose(extracted["t_e_ev"], 2.8, rel_tol=1.0e-12)
    assert isclose(extracted["b_plume_t"], 0.002, rel_tol=1.0e-12)

    res = coupler.step_coupling(
        dt_s=1.0e-7,
        i_beam_a=0.020,
        n_e_m3=extracted["n_e_m3"],
        t_e_ev=extracted["t_e_ev"],
        b_plume_t=extracted["b_plume_t"],
        phi_plume_v=extracted["phi_plume_v"],
        b_vec_rz_t=extracted["b_vec_rz_t"],
    )
    telem = coupler.telemetry_dict()
    assert REQUIRED_TELEMETRY_KEYS.issubset(set(telem.keys()))
    assert telem["V_coupling_V"] == res.V_coupling_V

    rate = coupler.macro_electrons_per_step(dt_s=1.5e-12, macro_weight=1.0e5)
    expected_rate = res.I_cathode_A * 1.5e-12 / (ELEMENTARY_CHARGE_C * 1.0e5)
    assert isclose(rate, expected_rate, rel_tol=1.0e-12)

    summary = coupler.summary()
    assert json.loads(json.dumps(summary))["mode"] == "current_regulated"


def test_serialization_round_trip_preserves_exact_trajectory() -> None:
    """JSON round-trip of config, state, and coupler produces bit-identical subsequent steps."""
    cfg = CathodePlumeConfig(
        mode="current_regulated",
        v_keeper_v=11.5,
        cathode_r_m=0.005,
        cathode_z_m=0.016,
        plume_capacitance_f=2.5e-9,
        history_window=64,
    )
    cfg_rt = CathodePlumeConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
    assert cfg_rt == cfg

    coupler_a = CathodePlumeCoupler(cfg, initial_beam_current_a=0.018)
    for k in range(35):
        i_b = 0.020 + 0.008 * np.sin(2.0 * pi * 1.0e5 * (k + 1) * 1.0e-7)
        coupler_a.step_coupling(
            dt_s=1.0e-7,
            i_beam_a=float(i_b),
            n_e_m3=1.0e17,
            t_e_ev=2.5,
            b_plume_t=0.0025,
        )

    payload = json.loads(json.dumps(coupler_a.to_dict()))
    coupler_b = CathodePlumeCoupler.from_dict(payload)
    assert coupler_b.config == coupler_a.config
    assert coupler_b.state.to_dict() == coupler_a.state.to_dict()

    # Subsequent steps must match to bit precision
    for k in range(35, 55):
        i_b = 0.020 + 0.008 * np.sin(2.0 * pi * 1.0e5 * (k + 1) * 1.0e-7)
        ra = coupler_a.step_coupling(
            dt_s=1.0e-7,
            i_beam_a=float(i_b),
            n_e_m3=1.0e17,
            t_e_ev=2.5,
            b_plume_t=0.0025,
        )
        rb = coupler_b.step_coupling(
            dt_s=1.0e-7,
            i_beam_a=float(i_b),
            n_e_m3=1.0e17,
            t_e_ev=2.5,
            b_plume_t=0.0025,
        )
        assert ra.to_dict() == rb.to_dict()


def test_validation_rejects_invalid_inputs() -> None:
    """Config, state, and step inputs fail closed on invalid types, NaNs, or unknown fields."""
    with pytest.raises(PIC2DValidationError):
        CathodePlumeConfig(mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(PIC2DValidationError):
        CathodePlumeConfig(v_keeper_v=-1.0)
    with pytest.raises(PIC2DValidationError):
        CathodePlumeConfig(plume_divergence_deg=89.0)
    with pytest.raises(PIC2DValidationError):
        CathodePlumeConfig(v_coupling_min_v=50.0, v_coupling_max_v=10.0)
    with pytest.raises(PIC2DValidationError):
        CathodePlumeConfig.from_dict({"unknown_param": 123})
    with pytest.raises(PIC2DValidationError):
        CathodePlumeState.from_dict({"v_coupling_v": 10.0})
    with pytest.raises(PIC2DValidationError):
        CathodePlumeCoupler.from_dict({"schema_version": 99, "config": {}, "state": {}})

    coupler = CathodePlumeCoupler(CathodePlumeConfig())
    with pytest.raises(PIC2DValidationError):
        coupler.step_coupling(
            dt_s=-1.0e-7, i_beam_a=0.02, n_e_m3=1.0e17, t_e_ev=2.5, b_plume_t=0.002
        )
    with pytest.raises(PIC2DValidationError):
        coupler.step_coupling(
            dt_s=1.0e-7, i_beam_a=float("nan"), n_e_m3=1.0e17, t_e_ev=2.5, b_plume_t=0.002
        )

    # Pure physics helpers sanity
    assert 5.0 <= coulomb_logarithm(1.0e17, 2.5) <= 25.0
    tr = plume_cross_field_transport(1.0e17, 2.5, 0.002)
    assert tr["mu_perp_m2_vs"] < tr["mu_parallel_m2_vs"]
    assert child_langmuir_perveance(1.0e-6, double_layer_gap_m(CathodePlumeConfig(), 1.0e17)) > 0.0
