"""CPU tests for the Section B3 anode RLC filter and cathode keeper external circuit."""

from __future__ import annotations

from math import cos, exp, isfinite, pi, sin, sqrt

import numpy as np
import pytest

from cft_revival.pic2d.external_circuit import (
    ExternalCircuitConfig,
    ExternalCircuitSolver,
    ExternalCircuitState,
    update_boundary_potential_device,
)
from cft_revival.pic2d.models import PIC2DValidationError

try:
    import warp as wp
except (ImportError, RuntimeError):  # pragma: no cover
    wp = None  # type: ignore[assignment]


def _analytical_rlc_load_step(
    cfg: ExternalCircuitConfig,
    i_step_a: float,
    t_s: float,
) -> tuple[float, float]:
    """Exact closed-form (v_cap(t), i_supply(t)) for a load current step 0 -> i_step_a.

    Initial condition at t = 0: open-circuit DC steady state v_cap(0) = V_ps,
    i_supply(0) = 0.
    """
    r_ohm = cfg.resistance_ohm
    l_h = cfg.inductance_h
    c_f = cfg.capacitance_f
    v_ps = cfg.supply_voltage_v

    v_ss = v_ps - r_ohm * i_step_a
    u0 = r_ohm * i_step_a
    du0 = -i_step_a / c_f

    alpha = r_ohm / (2.0 * l_h)
    omega0 = 1.0 / sqrt(l_h * c_f)
    zeta = alpha / omega0

    if abs(zeta - 1.0) < 1e-12:
        a_coef = u0
        b_coef = du0 + alpha * a_coef
        e = exp(-alpha * t_s)
        u = (a_coef + b_coef * t_s) * e
        du = (b_coef - alpha * (a_coef + b_coef * t_s)) * e
    elif zeta < 1.0:
        omega_d = omega0 * sqrt(1.0 - zeta * zeta)
        a_coef = u0
        b_coef = (du0 + alpha * a_coef) / omega_d
        e = exp(-alpha * t_s)
        cs = cos(omega_d * t_s)
        sn = sin(omega_d * t_s)
        u = e * (a_coef * cs + b_coef * sn)
        du = e * (
            (-alpha * a_coef + omega_d * b_coef) * cs
            + (-alpha * b_coef - omega_d * a_coef) * sn
        )
    else:
        beta = omega0 * sqrt(zeta * zeta - 1.0)
        s1 = -alpha + beta
        s2 = -alpha - beta
        c1 = (du0 - s2 * u0) / (s1 - s2)
        c2 = (s1 * u0 - du0) / (s1 - s2)
        e1 = exp(s1 * t_s)
        e2 = exp(s2 * t_s)
        u = c1 * e1 + c2 * e2
        du = c1 * s1 * e1 + c2 * s2 * e2

    return v_ss + u, i_step_a + c_f * du


class TestConfigAndState:
    def test_defaults_and_derived_properties(self) -> None:
        cfg = ExternalCircuitConfig()
        assert cfg.enabled is False
        assert cfg.regime == "rlc"
        expected_f0 = 1.0 / (2.0 * pi * sqrt(1.0e-4 * 1.0e-7))
        expected_z0 = sqrt(1.0e-4 / 1.0e-7)
        expected_zeta = 0.5 * 10.0 * sqrt(1.0e-7 / 1.0e-4)
        assert cfg.lc_resonant_frequency_hz == pytest.approx(expected_f0, rel=1e-12)
        assert cfg.characteristic_impedance_ohm == pytest.approx(expected_z0, rel=1e-12)
        assert cfg.damping_ratio == pytest.approx(expected_zeta, rel=1e-12)
        assert 45e3 < cfg.lc_resonant_frequency_hz < 55e3

    @pytest.mark.parametrize(
        ("inductance_h", "capacitance_f", "expected_regime", "has_lc"),
        [
            (1.0e-4, 1.0e-7, "rlc", True),
            (0.0, 1.0e-7, "rc", False),
            (1.0e-4, 0.0, "rl", False),
            (0.0, 0.0, "r", False),
        ],
    )
    def test_regime_detection(
        self,
        inductance_h: float,
        capacitance_f: float,
        expected_regime: str,
        has_lc: bool,
    ) -> None:
        cfg = ExternalCircuitConfig(inductance_h=inductance_h, capacitance_f=capacitance_f)
        assert cfg.regime == expected_regime
        if has_lc:
            assert cfg.lc_resonant_frequency_hz is not None
            assert cfg.damping_ratio is not None
            assert cfg.characteristic_impedance_ohm is not None
        else:
            assert cfg.lc_resonant_frequency_hz is None
            assert cfg.damping_ratio is None
            assert cfg.characteristic_impedance_ohm is None

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"resistance_ohm": -1.0},
            {"inductance_h": -1e-6},
            {"capacitance_f": -1e-9},
            {"cathode_keeper_drop_v": -5.0},
            {"cathode_impedance_ohm": -0.5},
            {"v_anode_min_v": 500.0, "v_anode_max_v": 400.0},
            {"supply_voltage_v": float("nan")},
            {"supply_voltage_v": float("inf")},
            {"enabled": 1},
            {"clamp_cathode_drop": "yes"},
        ],
    )
    def test_config_validation_rejects_invalid_inputs(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(PIC2DValidationError):
            ExternalCircuitConfig(**kwargs)  # type: ignore[arg-type]

    def test_config_and_state_dict_round_trip(self) -> None:
        cfg = ExternalCircuitConfig(
            enabled=True,
            supply_voltage_v=320.0,
            resistance_ohm=12.5,
            inductance_h=1.5e-4,
            capacitance_f=2.0e-7,
            cathode_keeper_drop_v=14.0,
            cathode_impedance_ohm=2.5,
            v_anode_min_v=10.0,
            v_anode_max_v=600.0,
            clamp_cathode_drop=False,
        )
        cfg_dict = cfg.to_dict()
        assert ExternalCircuitConfig.from_dict(cfg_dict) == cfg
        # Partial dict uses defaults for omitted keys
        partial = ExternalCircuitConfig.from_dict({"enabled": True, "supply_voltage_v": 250.0})
        assert partial.enabled is True
        assert partial.supply_voltage_v == 250.0
        assert partial.resistance_ohm == ExternalCircuitConfig().resistance_ohm

        with pytest.raises(PIC2DValidationError):
            ExternalCircuitConfig.from_dict({"unknown_key": 1.0})

        state = ExternalCircuitState(
            v_cap_v=295.0,
            i_supply_a=1.8,
            v_anode_v=276.5,
            v_cathode_drop_v=18.5,
            i_discharge_a=1.8,
            time_s=1.25e-4,
            steps=42,
        )
        state_dict = state.to_dict()
        restored = ExternalCircuitState.from_dict(state_dict)
        assert restored == state

        with pytest.raises(PIC2DValidationError):
            ExternalCircuitState.from_dict({"v_cap_v": 100.0})
        with pytest.raises(PIC2DValidationError):
            ExternalCircuitState.from_dict({**state_dict, "extra": 0.0})

    def test_summary_and_initial_steady_state(self) -> None:
        cfg = ExternalCircuitConfig(
            enabled=True,
            supply_voltage_v=300.0,
            resistance_ohm=10.0,
            cathode_keeper_drop_v=15.0,
            cathode_impedance_ohm=2.0,
        )
        solver = ExternalCircuitSolver(cfg, initial_discharge_current_a=2.0)
        st = solver.state
        assert st.i_supply_a == pytest.approx(2.0)
        assert st.v_cap_v == pytest.approx(280.0)
        assert st.v_cathode_drop_v == pytest.approx(19.0)
        assert st.v_anode_v == pytest.approx(261.0)
        assert st.time_s == 0.0
        assert st.steps == 0

        summary = solver.summary()
        assert summary["enabled"] is True
        assert summary["regime"] == "rlc"
        assert summary["v_anode_v"] == pytest.approx(261.0)
        assert summary["v_anode_clamped"] is False
        assert ExternalCircuitConfig.from_dict(summary["config"]) == cfg
        assert ExternalCircuitState.from_dict(summary["state"]) == st


class TestAnalyticalResponses:
    @pytest.mark.parametrize(
        ("label", "zeta_target"),
        [
            ("underdamped", 0.25),
            ("critically_damped", 1.0),
            ("overdamped", 2.0),
        ],
    )
    def test_rlc_step_response_matches_analytical(
        self,
        label: str,
        zeta_target: float,
    ) -> None:
        l_h = 1.0e-4
        c_f = 1.0e-7
        z0 = sqrt(l_h / c_f)
        r_ohm = 2.0 * zeta_target * z0
        cfg = ExternalCircuitConfig(
            enabled=True,
            supply_voltage_v=300.0,
            resistance_ohm=r_ohm,
            inductance_h=l_h,
            capacitance_f=c_f,
        )
        assert cfg.damping_ratio == pytest.approx(zeta_target, rel=1e-12)

        solver = ExternalCircuitSolver(cfg, initial_discharge_current_a=0.0)
        f0 = cfg.lc_resonant_frequency_hz
        assert f0 is not None
        dt = 1.0 / (500.0 * f0)
        i_step = 2.5
        n_steps = 1500  # 3 resonant periods

        max_rel_v_err = 0.0
        max_rel_i_err = 0.0
        for step_idx in range(1, n_steps + 1):
            st = solver.step(dt, i_step)
            t = step_idx * dt
            v_exact, i_exact = _analytical_rlc_load_step(cfg, i_step, t)
            rel_v = abs(st.v_cap_v - v_exact) / max(abs(v_exact), 1.0)
            rel_i = abs(st.i_supply_a - i_exact) / max(i_step, 1.0)
            max_rel_v_err = max(max_rel_v_err, rel_v)
            max_rel_i_err = max(max_rel_i_err, rel_i)

        assert max_rel_v_err < 1e-4, f"{label}: v_cap rel err {max_rel_v_err}"
        assert max_rel_i_err < 1e-4, f"{label}: i_supply rel err {max_rel_i_err}"

    def test_rc_exponential_charging_and_discharging(self) -> None:
        r_ohm = 25.0
        c_f = 4.0e-7
        tau = r_ohm * c_f  # 10 us
        v_ps = 300.0
        cfg = ExternalCircuitConfig(
            enabled=True,
            supply_voltage_v=v_ps,
            resistance_ohm=r_ohm,
            inductance_h=0.0,
            capacitance_f=c_f,
        )
        assert cfg.regime == "rc"

        # Charging from v_cap = 0 with I_d = 0
        init_zero = ExternalCircuitState(
            v_cap_v=0.0,
            i_supply_a=v_ps / r_ohm,
            v_anode_v=0.0,
            v_cathode_drop_v=0.0,
            i_discharge_a=0.0,
        )
        solver = ExternalCircuitSolver(cfg, initial_state=init_zero)
        dt = tau / 200.0
        max_err_charge = 0.0
        for k in range(1, 1001):  # 5 time constants
            st = solver.step(dt, 0.0)
            t = k * dt
            v_exact = v_ps * (1.0 - exp(-t / tau))
            i_exact = (v_ps - v_exact) / r_ohm
            max_err_charge = max(
                max_err_charge,
                abs(st.v_cap_v - v_exact) / v_ps,
                abs(st.i_supply_a - i_exact) / (v_ps / r_ohm),
            )
        assert max_err_charge < 1e-4

        # Discharging under load step I_d = 4 A from full charge v_cap = V_ps
        solver_load = ExternalCircuitSolver(cfg, initial_discharge_current_a=0.0)
        i_load = 4.0
        max_err_discharge = 0.0
        for k in range(1, 1001):
            st = solver_load.step(dt, i_load)
            t = k * dt
            v_exact = (v_ps - r_ohm * i_load) + r_ohm * i_load * exp(-t / tau)
            i_exact = i_load * (1.0 - exp(-t / tau))
            max_err_discharge = max(
                max_err_discharge,
                abs(st.v_cap_v - v_exact) / v_ps,
                abs(st.i_supply_a - i_exact) / i_load,
            )
        assert max_err_discharge < 1e-4

        # Ideal voltage source RC (L = 0, R = 0, C > 0)
        cfg_ideal = ExternalCircuitConfig(
            enabled=True,
            supply_voltage_v=300.0,
            resistance_ohm=0.0,
            inductance_h=0.0,
            capacitance_f=1.0e-7,
        )
        solver_ideal = ExternalCircuitSolver(cfg_ideal)
        st_ideal = solver_ideal.step(1e-6, 3.5)
        assert st_ideal.v_cap_v == pytest.approx(300.0)
        assert st_ideal.i_supply_a == pytest.approx(3.5)

    def test_substeps_improves_or_matches_accuracy(self) -> None:
        cfg = ExternalCircuitConfig(
            enabled=True,
            supply_voltage_v=300.0,
            resistance_ohm=10.0,
            inductance_h=1.0e-4,
            capacitance_f=1.0e-7,
        )
        dt_coarse = 2.0e-6
        s_sub = ExternalCircuitSolver(cfg, initial_discharge_current_a=0.0)
        s_fine = ExternalCircuitSolver(cfg, initial_discharge_current_a=0.0)

        st_sub = s_sub.step(dt_coarse, 2.0, substeps=20)
        for _ in range(20):
            st_fine = s_fine.step(dt_coarse / 20, 2.0)

        assert st_sub.v_cap_v == pytest.approx(st_fine.v_cap_v, rel=1e-13, abs=1e-13)
        assert st_sub.i_supply_a == pytest.approx(st_fine.i_supply_a, rel=1e-13, abs=1e-13)
        assert st_sub.time_s == pytest.approx(dt_coarse, rel=1e-13)
        assert st_sub.steps == 1


class TestRegimesKeeperAndClamping:
    def test_rl_ballast_regime(self) -> None:
        cfg = ExternalCircuitConfig(
            enabled=True,
            supply_voltage_v=300.0,
            resistance_ohm=10.0,
            inductance_h=2.0e-4,
            capacitance_f=0.0,
        )
        assert cfg.regime == "rl"
        solver = ExternalCircuitSolver(cfg, initial_discharge_current_a=1.0)

        # Constant current -> zero di/dt -> purely resistive drop
        st1 = solver.step(1.0e-5, 1.0)
        assert st1.i_supply_a == pytest.approx(1.0)
        assert st1.v_cap_v == pytest.approx(290.0)

        # Linear ramp +1 A over 10 us -> di/dt = 1e5 A/s -> L * di/dt = 20 V
        st2 = solver.step(1.0e-5, 2.0)
        assert st2.i_supply_a == pytest.approx(2.0)
        assert st2.v_cap_v == pytest.approx(300.0 - 10.0 * 2.0 - 2.0e-4 * 1.0e5)
        assert st2.v_anode_v == pytest.approx(260.0)

        # Explicit i_discharge_prev override
        st3 = solver.step(1.0e-5, 1.5, i_discharge_prev=2.5)
        assert st3.v_cap_v == pytest.approx(300.0 - 10.0 * 1.5 - 2.0e-4 * (-1.0 / 1.0e-5))

    def test_pure_resistive_regime_and_cathode_keeper_drop(self) -> None:
        cfg = ExternalCircuitConfig(
            enabled=True,
            supply_voltage_v=300.0,
            resistance_ohm=12.0,
            inductance_h=0.0,
            capacitance_f=0.0,
            cathode_keeper_drop_v=18.0,
            cathode_impedance_ohm=3.0,
            clamp_cathode_drop=True,
        )
        assert cfg.regime == "r"
        solver = ExternalCircuitSolver(cfg)

        st = solver.step(1.0e-6, 2.0)
        assert st.i_supply_a == pytest.approx(2.0)
        assert st.v_cap_v == pytest.approx(276.0)
        assert st.v_cathode_drop_v == pytest.approx(24.0)
        assert st.v_anode_v == pytest.approx(252.0)

        # Reverse current large enough to make V_k0 + R_k * I_d negative -> clamped to 0
        st_rev = solver.step(1.0e-6, -10.0)
        assert st_rev.v_cathode_drop_v == pytest.approx(0.0)
        assert st_rev.v_anode_v == pytest.approx(420.0)

        # With clamp_cathode_drop=False, negative drop is preserved
        cfg_unclamped = ExternalCircuitConfig(
            enabled=True,
            supply_voltage_v=300.0,
            resistance_ohm=12.0,
            inductance_h=0.0,
            capacitance_f=0.0,
            cathode_keeper_drop_v=18.0,
            cathode_impedance_ohm=3.0,
            clamp_cathode_drop=False,
        )
        st_unclamped = ExternalCircuitSolver(cfg_unclamped).step(1.0e-6, -10.0)
        assert st_unclamped.v_cathode_drop_v == pytest.approx(-12.0)
        assert st_unclamped.v_anode_v == pytest.approx(432.0)

    def test_anode_voltage_clamping_bounds(self) -> None:
        cfg = ExternalCircuitConfig(
            enabled=True,
            supply_voltage_v=300.0,
            resistance_ohm=10.0,
            inductance_h=0.0,
            capacitance_f=0.0,
            cathode_keeper_drop_v=20.0,
            v_anode_min_v=50.0,
            v_anode_max_v=350.0,
        )
        solver = ExternalCircuitSolver(cfg)

        # High discharge current pushes v_cap - v_k below v_anode_min_v
        st_low = solver.step(1.0e-6, 40.0)
        assert st_low.v_cap_v == pytest.approx(-100.0)
        assert st_low.v_anode_v == pytest.approx(50.0)
        assert solver.summary()["v_anode_clamped"] is True

        # Negative current pushes v_cap - v_k above v_anode_max_v
        st_high = solver.step(1.0e-6, -20.0)
        assert st_high.v_cap_v == pytest.approx(500.0)
        assert st_high.v_anode_v == pytest.approx(350.0)
        assert solver.summary()["v_anode_clamped"] is True


class TestAStabilityAndACImpedance:
    def test_unconditional_a_stability_at_huge_dt(self) -> None:
        cfg = ExternalCircuitConfig(
            enabled=True,
            supply_voltage_v=300.0,
            resistance_ohm=20.0,
            inductance_h=1.0e-4,
            capacitance_f=1.0e-7,
        )
        f0 = cfg.lc_resonant_frequency_hz
        assert f0 is not None
        dt_huge = 100.0 / f0  # 100x resonant period per single step!

        solver = ExternalCircuitSolver(cfg, initial_discharge_current_a=0.0)
        i_target = 3.0
        v_ss = cfg.supply_voltage_v - cfg.resistance_ohm * i_target

        max_v_dev = 0.0
        max_i_dev = 0.0
        for _ in range(4000):
            st = solver.step(dt_huge, i_target)
            assert isfinite(st.v_cap_v) and isfinite(st.i_supply_a) and isfinite(st.v_anode_v)
            max_v_dev = max(max_v_dev, abs(st.v_cap_v - v_ss))
            max_i_dev = max(max_i_dev, abs(st.i_supply_a - i_target))

        # Stays strictly bounded throughout (no oscillation blow-up)
        assert max_v_dev < 200.0
        assert max_i_dev < 20.0

        # Converges to exact DC steady state
        final = solver.state
        assert final.v_cap_v == pytest.approx(v_ss, rel=1e-3, abs=1e-2)
        assert final.i_supply_a == pytest.approx(i_target, rel=1e-3, abs=1e-3)

    @pytest.mark.parametrize("freq_hz", [15.0e3, 50.0e3, 120.0e3])
    def test_ac_breathing_mode_output_impedance(self, freq_hz: float) -> None:
        cfg = ExternalCircuitConfig(
            enabled=True,
            supply_voltage_v=300.0,
            resistance_ohm=10.0,
            inductance_h=1.0e-4,
            capacitance_f=1.0e-7,
            cathode_keeper_drop_v=15.0,
            cathode_impedance_ohm=2.0,
        )
        solver = ExternalCircuitSolver(cfg, initial_discharge_current_a=2.0)

        i0 = 2.0
        di = 0.4
        omega = 2.0 * pi * freq_hz
        period = 1.0 / freq_hz
        steps_per_period = 200
        dt = period / steps_per_period

        # Ring out initial transient: tau_damp = 2L/R = 20 us; run >= 300 us and >= 10 cycles
        warmup_cycles = max(10, int(np.ceil(3.0e-4 / period)))
        measure_cycles = 4
        total_steps = (warmup_cycles + measure_cycles) * steps_per_period
        measure_start = warmup_cycles * steps_per_period

        v_samples: list[float] = []
        i_prev = i0
        for step_idx in range(1, total_steps + 1):
            t = step_idx * dt
            i_curr = i0 + di * sin(omega * t)
            st = solver.step(dt, i_curr, i_discharge_prev=i_prev)
            i_prev = i_curr
            if step_idx > measure_start:
                v_samples.append(st.v_anode_v)

        v_arr = np.asarray(v_samples, dtype=np.float64)
        dv_amp_pp = 0.5 * (float(v_arr.max()) - float(v_arr.min()))
        z_measured = dv_amp_pp / di
        z_exact = abs(solver.output_impedance(freq_hz))

        assert abs(z_measured - z_exact) / z_exact < 0.01

    def test_output_impedance_all_regimes_and_edge_cases(self) -> None:
        # Pure R
        s_r = ExternalCircuitSolver(
            ExternalCircuitConfig(
                resistance_ohm=8.0,
                inductance_h=0.0,
                capacitance_f=0.0,
                cathode_impedance_ohm=2.0,
            )
        )
        assert s_r.output_impedance(50e3) == pytest.approx(complex(10.0, 0.0))

        # RL
        s_rl = ExternalCircuitSolver(
            ExternalCircuitConfig(
                resistance_ohm=5.0,
                inductance_h=1.0e-4,
                capacitance_f=0.0,
                cathode_impedance_ohm=1.5,
            )
        )
        f = 20e3
        assert s_rl.output_impedance(f) == pytest.approx(complex(6.5, 2.0 * pi * f * 1.0e-4))

        # RC
        s_rc = ExternalCircuitSolver(
            ExternalCircuitConfig(
                resistance_ohm=10.0,
                inductance_h=0.0,
                capacitance_f=1.0e-7,
                cathode_impedance_ohm=1.0,
            )
        )
        assert s_rc.output_impedance(0.0) == pytest.approx(complex(11.0, 0.0))
        expected_rc = 10.0 / complex(1.0, 2.0 * pi * f * 10.0 * 1.0e-7) + 1.0
        assert s_rc.output_impedance(f) == pytest.approx(expected_rc)

        # Undamped LC pole at exact resonant frequency does not crash with ZeroDivisionError
        cfg_undamped = ExternalCircuitConfig(
            resistance_ohm=0.0,
            inductance_h=1.0e-4,
            capacitance_f=1.0e-7,
        )
        s_undamped = ExternalCircuitSolver(cfg_undamped)
        f0 = cfg_undamped.lc_resonant_frequency_hz
        assert f0 is not None
        z_pole = s_undamped.output_impedance(f0)
        assert not isfinite(abs(z_pole)) or abs(z_pole) > 1e12

        with pytest.raises(PIC2DValidationError):
            s_r.output_impedance(-1.0)


@pytest.mark.skipif(wp is None, reason="NVIDIA Warp is not installed")
class TestWarpBoundaryUpdateCPU:
    def test_update_boundary_potential_device_cpu_in_place(self) -> None:
        assert wp is not None
        device = "cpu"

        # Simulate a 2D mesh flattened to 1D with anode (mask=1), exit, backing, and interior nodes
        nr, nz = 6, 8
        n_nodes = nr * nz
        rng = np.random.default_rng(12345)
        boundary_host = rng.uniform(-5.0, 25.0, size=n_nodes).astype(np.float64)

        anode_mask_2d = np.zeros((nr, nz), dtype=np.int32)
        anode_mask_2d[:4, 0] = 1  # anode face along z = 0 for r < r_bore
        anode_mask_host = anode_mask_2d.ravel()

        # Assign distinct known initial Dirichlet values to anode and non-anode nodes
        boundary_host[anode_mask_host == 1] = 300.0
        boundary_host[nr * nz - 1] = -12.5  # sentinel non-anode node
        original_non_anode = boundary_host[anode_mask_host == 0].copy()

        d_boundary = wp.array(boundary_host, dtype=wp.float64, device=device)
        d_anode_mask = wp.array(anode_mask_host, dtype=wp.int32, device=device)
        original_ptr = d_boundary.ptr

        new_v_anode = 273.45
        update_boundary_potential_device(d_boundary, d_anode_mask, new_v_anode, device=device)

        # In-place update preserves buffer address (CUDA graph stability)
        assert d_boundary.ptr == original_ptr

        updated = d_boundary.numpy()
        assert np.all(updated[anode_mask_host == 1] == new_v_anode)
        assert np.array_equal(updated[anode_mask_host == 0], original_non_anode)

        # Second update to verify repeated calls work cleanly
        update_boundary_potential_device(d_boundary, d_anode_mask, 312.75, device=device)
        updated2 = d_boundary.numpy()
        assert np.all(updated2[anode_mask_host == 1] == 312.75)
        assert np.array_equal(updated2[anode_mask_host == 0], original_non_anode)

    def test_update_boundary_potential_device_validation(self) -> None:
        assert wp is not None
        device = "cpu"
        d_boundary = wp.zeros(8, dtype=wp.float64, device=device)
        d_mask_ok = wp.zeros(8, dtype=wp.int32, device=device)
        d_mask_bad_len = wp.zeros(4, dtype=wp.int32, device=device)
        d_mask_bad_dtype = wp.zeros(8, dtype=wp.float64, device=device)

        with pytest.raises(PIC2DValidationError):
            update_boundary_potential_device(d_boundary, d_mask_bad_len, 250.0, device=device)
        with pytest.raises(PIC2DValidationError):
            update_boundary_potential_device(d_boundary, d_mask_bad_dtype, 250.0, device=device)
        with pytest.raises(PIC2DValidationError):
            update_boundary_potential_device(d_boundary, d_mask_ok, float("nan"), device=device)
