"""Physics and CPU/Warp parity tests for the exact-angle & sub-cycled magnetized pusher."""

from __future__ import annotations

from math import atan2, cos, pi, sin, sqrt

import numpy as np
import pytest

from cft_revival.pic2d import kernels
from cft_revival.pic2d.magnetized_pusher import (
    MagnetizedPusherConfig,
    compute_substep_counts,
    exact_angle_boris_push,
    magnetic_moment_j_per_t,
    push_magnetized,
    run_exact_angle_boris_warp,
    run_subcycled_push_warp,
    subcycled_curved_b_push,
)
from cft_revival.pic2d.models import (
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EV_J,
    LIGHT_SPEED_M_PER_S,
    ChannelGeometry,
    Grid2D,
    PIC2DValidationError,
    xenon_ion_species,
)


def _warp_available() -> bool:
    try:
        import warp  # noqa: F401
    except ImportError:
        return False
    return True


def _warp_cuda_available() -> bool:
    try:
        import warp as wp
    except ImportError:
        return False
    return bool(wp.is_cuda_available())


def _wrap_angle(angle: float) -> float:
    return (angle + pi) % (2.0 * pi) - pi


def _speed_from_ev(energy_ev: float, mass_kg: float = ELECTRON_MASS_KG) -> float:
    gamma = 1.0 + energy_ev * EV_J / (mass_kg * LIGHT_SPEED_M_PER_S**2)
    return LIGHT_SPEED_M_PER_S * sqrt(1.0 - 1.0 / (gamma * gamma))


def _mirror_field_fn(b0_t: float, length_m: float):
    """Divergence-free axisymmetric magnetic mirror: B_z = B_0 (1 + (z/L)^2), B_r = -B_0 r z / L^2."""

    inv_l2 = 1.0 / (length_m * length_m)

    def _eval(r_m: np.ndarray, z_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        br = -b0_t * r_m * z_m * inv_l2
        bz = b0_t * (1.0 + (z_m * z_m) * inv_l2)
        return br, bz

    return _eval


def _mirror_grid_arrays(grid: Grid2D, b0_t: float, length_m: float) -> tuple[np.ndarray, np.ndarray]:
    r_nodes = grid.r_m[:, None]
    z_nodes = grid.z_m[None, :]
    br, bz = _mirror_field_fn(b0_t, length_m)(r_nodes, z_nodes)
    br_full = np.ascontiguousarray(np.broadcast_to(br, grid.node_shape), dtype=np.float64)
    bz_full = np.ascontiguousarray(np.broadcast_to(bz, grid.node_shape), dtype=np.float64)
    return br_full, bz_full


def test_config_validation_and_to_dict() -> None:
    cfg = MagnetizedPusherConfig()
    assert cfg.mode == "exact_angle"
    assert cfg.max_sub_omega_ce_dt == 0.2
    assert cfg.max_substeps == 16
    assert cfg.to_dict() == {
        "mode": "exact_angle",
        "max_sub_omega_ce_dt": 0.2,
        "max_substeps": 16,
    }

    sub_cfg = MagnetizedPusherConfig(mode="subcycled", max_sub_omega_ce_dt=0.15, max_substeps=32)
    assert sub_cfg.to_dict()["mode"] == "subcycled"
    assert sub_cfg.to_dict()["max_substeps"] == 32

    with pytest.raises(PIC2DValidationError):
        MagnetizedPusherConfig(mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(PIC2DValidationError):
        MagnetizedPusherConfig(max_sub_omega_ce_dt=0.0)
    with pytest.raises(PIC2DValidationError):
        MagnetizedPusherConfig(max_sub_omega_ce_dt=float("nan"))
    with pytest.raises(PIC2DValidationError):
        MagnetizedPusherConfig(max_substeps=0)
    with pytest.raises(PIC2DValidationError):
        MagnetizedPusherConfig(max_substeps=True)  # type: ignore[arg-type]


def test_exact_cyclotron_frequency_and_energy_at_large_omega_dt() -> None:
    """In uniform B_z = 0.3 T at omega_ce * dt = 2.5, exact-angle Boris hits exact phase (<1e-12)
    and preserves |v|^2 (<1e-13), whereas standard Boris suffers >25% phase compression."""

    b_z = 0.3
    speed = _speed_from_ev(25.0)
    c2 = LIGHT_SPEED_M_PER_S**2
    gamma = 1.0 / sqrt(1.0 - (speed * speed) / c2)
    omega_ce = ELEMENTARY_CHARGE_C * b_z / (ELECTRON_MASS_KG * gamma)
    omega_dt = 2.5
    dt = omega_dt / omega_ce

    vx_e = np.array([speed * 0.8])
    vy_e = np.array([0.0])
    vz_e = np.array([speed * 0.6])
    vx_b = vx_e.copy()
    vy_b = vy_e.copy()
    vz_b = vz_e.copy()

    zeros = np.zeros(1)
    bz = np.array([b_z])
    v2_init = float(vx_e[0] ** 2 + vy_e[0] ** 2 + vz_e[0] ** 2)

    max_phase_err_exact = 0.0
    max_v2_rel_err_exact = 0.0
    boris_step_phase_errs = []

    steps = 40
    for step in range(1, steps + 1):
        vx_e, vy_e, vz_e = exact_angle_boris_push(
            vx_e, vy_e, vz_e, zeros, zeros, zeros, bz, -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG, dt
        )
        vx_b, vy_b, vz_b = kernels.boris_push(
            vx_b, vy_b, vz_b, zeros, zeros, zeros, bz, -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG, dt
        )

        # For q = -e and B = +B_z z_hat, velocity rotates counter-clockwise in (x, y) by +omega_ce * dt.
        exact_phase = _wrap_angle(step * omega_dt)
        got_exact = atan2(float(vy_e[0]), float(vx_e[0]))
        max_phase_err_exact = max(max_phase_err_exact, abs(_wrap_angle(got_exact - exact_phase)))

        v2_now = float(vx_e[0] ** 2 + vy_e[0] ** 2 + vz_e[0] ** 2)
        max_v2_rel_err_exact = max(max_v2_rel_err_exact, abs(v2_now / v2_init - 1.0))

        if step == 1:
            got_boris = atan2(float(vy_b[0]), float(vx_b[0]))
            boris_step_phase_errs.append(abs(_wrap_angle(got_boris - exact_phase)))

    assert max_phase_err_exact < 1.0e-12
    assert max_v2_rel_err_exact < 1.0e-13
    assert float(vz_e[0]) == pytest.approx(speed * 0.6, rel=1e-14)
    # Standard Boris compresses angle to 2*atan(2.5/2) = 1.792 rad vs 2.5 rad (>28% relative error).
    assert boris_step_phase_errs[0] / omega_dt > 0.25


def test_exact_angle_zero_singularity_at_pi_and_zero_b_and_reversibility() -> None:
    """Verify no pole at theta = pi (or 3*pi), smooth |B|=0 limit, relativistic accuracy, and time reversibility."""

    b_z = 0.3
    # Relativistic electron at v = 0.3 c
    v_rel = 0.3 * LIGHT_SPEED_M_PER_S
    gamma_rel = 1.0 / sqrt(1.0 - 0.3 * 0.3)
    omega_rel = ELEMENTARY_CHARGE_C * b_z / (ELECTRON_MASS_KG * gamma_rel)

    for multiple in (pi, 3.0 * pi):
        dt = multiple / omega_rel
        vx = np.array([v_rel * 0.8])
        vy = np.array([v_rel * 0.6])
        vz = np.array([0.0])
        zeros = np.zeros(1)
        bz = np.array([b_z])
        vx_n, vy_n, vz_n = exact_angle_boris_push(
            vx, vy, vz, zeros, zeros, zeros, bz, -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG, dt
        )
        assert np.all(np.isfinite(vx_n)) and np.all(np.isfinite(vy_n))
        # Rotation by odd multiple of pi flips perpendicular velocity exactly.
        assert float(vx_n[0]) == pytest.approx(-float(vx[0]), rel=1e-13, abs=1e-6)
        assert float(vy_n[0]) == pytest.approx(-float(vy[0]), rel=1e-13, abs=1e-6)
        assert float(vz_n[0]) == pytest.approx(0.0, abs=1e-12)

    # Pure electric field (|B| = 0) matches standard boris_push to roundoff
    rng = np.random.default_rng(7)
    n = 64
    vx = rng.standard_normal(n) * 1.0e6
    vy = rng.standard_normal(n) * 1.0e6
    vz = rng.standard_normal(n) * 1.0e6
    ex = rng.standard_normal(n) * 5.0e4
    ez = rng.standard_normal(n) * 5.0e4
    zeros = np.zeros(n)
    dt_e = 5.0e-12
    e_vx, e_vy, e_vz = exact_angle_boris_push(
        vx, vy, vz, ex, ez, zeros, zeros, -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG, dt_e
    )
    b_vx, b_vy, b_vz = kernels.boris_push(
        vx, vy, vz, ex, ez, zeros, zeros, -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG, dt_e
    )
    assert np.allclose(e_vx, b_vx, rtol=1e-13, atol=1e-8)
    assert np.allclose(e_vy, b_vy, rtol=1e-13, atol=1e-8)
    assert np.allclose(e_vz, b_vz, rtol=1e-13, atol=1e-8)

    # Time reversibility in combined oblique E, B (non-relativistic)
    bx = rng.standard_normal(n) * 0.2
    bz = rng.standard_normal(n) * 0.2
    dt_rev = 4.0e-11
    f_vx, f_vy, f_vz = exact_angle_boris_push(
        vx, vy, vz, ex, ez, bx, bz, -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG, dt_rev
    )
    r_vx, r_vy, r_vz = exact_angle_boris_push(
        f_vx, f_vy, f_vz, ex, ez, bx, bz, -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG, -dt_rev
    )
    assert np.allclose(r_vx, vx, rtol=1e-10, atol=1e-4)
    assert np.allclose(r_vy, vy, rtol=1e-10, atol=1e-4)
    assert np.allclose(r_vz, vz, rtol=1e-10, atol=1e-4)

    # Empty array & superluminal input handling
    empty = np.empty(0, dtype=np.float64)
    evx, evy, evz = exact_angle_boris_push(
        empty, empty, empty, empty, empty, empty, empty, -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG, dt_e
    )
    assert evx.size == 0 and evy.size == 0 and evz.size == 0
    with pytest.raises(PIC2DValidationError):
        exact_angle_boris_push(
            np.array([LIGHT_SPEED_M_PER_S]),
            np.zeros(1),
            np.zeros(1),
            np.zeros(1),
            np.zeros(1),
            np.zeros(1),
            np.array([0.1]),
            -ELEMENTARY_CHARGE_C,
            ELECTRON_MASS_KG,
            dt_e,
        )


def test_exb_drift_velocity_at_omega_ce_dt_2() -> None:
    """Verify exact v_E = E x B / B^2 drift velocity at omega_ce * dt = 2.0."""

    b_z = 0.2
    e_r = 2.0e4
    v_exb_exact = -e_r / b_z  # E = +E_r r_hat, B = +B_z z_hat -> E x B / B^2 = -(E_r / B_z) theta_hat
    omega_ce = ELEMENTARY_CHARGE_C * b_z / ELECTRON_MASS_KG
    dt = 2.0 / omega_ce

    # 1) Stationary drift for both electron and Xe+ ion
    for charge, mass in (
        (-ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG),
        (xenon_ion_species(1.0).charge_c, xenon_ion_species(1.0).mass_kg),
    ):
        vx = np.array([0.0])
        vy = np.array([v_exb_exact])
        vz = np.array([0.0])
        ex = np.array([e_r])
        ez = np.zeros(1)
        bx = np.zeros(1)
        bz = np.array([b_z])
        for _ in range(25):
            vx, vy, vz = exact_angle_boris_push(vx, vy, vz, ex, ez, bx, bz, charge, mass, dt)
        assert float(vx[0]) == pytest.approx(0.0, abs=1.0e-7)
        assert float(vy[0]) == pytest.approx(v_exb_exact, rel=1.0e-12)
        assert float(vz[0]) == pytest.approx(0.0, abs=1.0e-7)

    # 2) Oblique E perp B at omega_ce * dt = 2.0
    bx_ob = 0.12
    bz_ob = 0.16  # |B| = 0.2 T
    ex_ob = 1.6e4
    ez_ob = -1.2e4  # E . B = 0, (E x B)_y = E_z B_x - E_x B_z = -4000 -> v_Ey = -1e5 m/s
    v_ey_ob = (ez_ob * bx_ob - ex_ob * bz_ob) / (bx_ob * bx_ob + bz_ob * bz_ob)
    vx = np.array([0.0])
    vy = np.array([v_ey_ob])
    vz = np.array([0.0])
    for _ in range(20):
        vx, vy, vz = exact_angle_boris_push(
            vx,
            vy,
            vz,
            np.array([ex_ob]),
            np.array([ez_ob]),
            np.array([bx_ob]),
            np.array([bz_ob]),
            -ELEMENTARY_CHARGE_C,
            ELECTRON_MASS_KG,
            dt,
        )
    assert float(vx[0]) == pytest.approx(0.0, abs=1.0e-7)
    assert float(vy[0]) == pytest.approx(v_ey_ob, rel=1.0e-12)
    assert float(vz[0]) == pytest.approx(0.0, abs=1.0e-7)

    # 3) Gyrating electron + E x B drift at omega_ce * dt = 2.0 in large-radius cylindrical frame
    v_therm = _speed_from_ev(2.0)
    r = np.array([10.0])  # large radius so rho_L / r ~ 1e-6
    z = np.array([0.0])
    vr = np.array([v_therm])
    vt = np.array([v_exb_exact])
    vz = np.array([0.0])
    theta_acc = 0.0
    steps = 4000
    for _ in range(steps):
        vr, vt, vz = exact_angle_boris_push(
            vr,
            vt,
            vz,
            np.array([e_r]),
            np.zeros(1),
            np.zeros(1),
            np.array([b_z]),
            -ELEMENTARY_CHARGE_C,
            ELECTRON_MASS_KG,
            dt,
        )
        r, z, vr, vt, cos_a, sin_a = kernels.advance_positions(r, z, vr, vt, vz, dt)
        theta_acc += atan2(float(sin_a[0]), float(cos_a[0]))
    mean_v_theta = float(r[0]) * theta_acc / (steps * dt)
    assert mean_v_theta == pytest.approx(v_exb_exact, rel=3.0e-3)


def test_magnetic_mirror_adiabatic_invariance_and_reflection() -> None:
    """In B_z(z) = B_0 (1 + (z/L)^2), B_r = -(r/2) dB_z/dz at omega_ce_max * dt = 2.5:
    subcycled_curved_b_push reflects cleanly at B_mirror = B_0 / sin^2(alpha_0) and conserves
    mu and kinetic energy to < 1% with accurate gyro-radius, whereas unsubcycled single-step
    Boris breaks adiabaticity (>1% mu error) and inflates the mirror gyro-radius by >20%."""

    b0 = 0.1
    length_m = 0.01
    b_fn = _mirror_field_fn(b0, length_m)

    energy_ev = 10.0
    speed = _speed_from_ev(energy_ev)
    alpha0 = 40.0 * pi / 180.0  # B_mirror = B_0 / sin^2(40 deg) = 0.2420 T
    v_perp0 = speed * sin(alpha0)
    v_par0 = speed * cos(alpha0)
    b_mirror_exact = b0 / (sin(alpha0) ** 2)
    z_mirror_exact = length_m * (cos(alpha0) / sin(alpha0))

    # Off-axis launch so the gyrating electron traverses genuine B_r(r, z) = -(r/2) dB_z/dz gradients
    r0 = 3.5e-3
    omega_max = ELEMENTARY_CHARGE_C * b_mirror_exact / ELECTRON_MASS_KG
    dt = 2.5 / omega_max  # omega_ce_max * dt = 2.5

    cfg_sub = MagnetizedPusherConfig(mode="subcycled", max_sub_omega_ce_dt=0.2, max_substeps=16)

    # --- Sub-cycled curved-B pusher ---
    r_s = np.array([r0])
    z_s = np.array([0.0])
    vr_s = np.array([v_perp0])
    vt_s = np.array([0.0])
    vz_s = np.array([v_par0])
    zeros = np.zeros(1)

    br0, bz0 = b_fn(r_s, z_s)
    mu0 = float(magnetic_moment_j_per_t(vr_s, vt_s, vz_s, br0, bz0, ELECTRON_MASS_KG)[0])
    ke0 = float(vr_s[0] ** 2 + vt_s[0] ** 2 + vz_s[0] ** 2)

    z_max_sub = 0.0
    b_at_turn_sub = 0.0
    max_mu_rel_err_sub = 0.0
    max_ke_rel_err_sub = 0.0
    max_n_sub_seen = 0
    r_min_mirror_sub = float("inf")
    r_max_mirror_sub = 0.0
    reflected_sub = False

    n_steps = 1200
    for _ in range(n_steps):
        res = subcycled_curved_b_push(
            r_s,
            z_s,
            vr_s,
            vt_s,
            vz_s,
            zeros,
            zeros,
            -ELEMENTARY_CHARGE_C,
            ELECTRON_MASS_KG,
            dt,
            b_field_fn=b_fn,
            config=cfg_sub,
        )
        r_s, z_s, vr_s, vt_s, vz_s = (
            res.r_m,
            res.z_m,
            res.vr_m_per_s,
            res.vt_m_per_s,
            res.vz_m_per_s,
        )
        max_n_sub_seen = max(max_n_sub_seen, int(res.n_sub[0]))
        br, bz = b_fn(r_s, z_s)
        b_mag = float(np.hypot(br[0], bz[0]))
        if float(z_s[0]) > z_max_sub:
            z_max_sub = float(z_s[0])
            b_at_turn_sub = b_mag
        if float(z_s[0]) > 0.9 * z_mirror_exact:
            r_min_mirror_sub = min(r_min_mirror_sub, float(r_s[0]))
            r_max_mirror_sub = max(r_max_mirror_sub, float(r_s[0]))
        mu_now = float(magnetic_moment_j_per_t(vr_s, vt_s, vz_s, br, bz, ELECTRON_MASS_KG)[0])
        ke_now = float(vr_s[0] ** 2 + vt_s[0] ** 2 + vz_s[0] ** 2)
        max_mu_rel_err_sub = max(max_mu_rel_err_sub, abs(mu_now / mu0 - 1.0))
        max_ke_rel_err_sub = max(max_ke_rel_err_sub, abs(ke_now / ke0 - 1.0))
        if float(vz_s[0]) < 0.0 and float(z_s[0]) < 0.25 * z_mirror_exact:
            reflected_sub = True
            break

    assert reflected_sub, "Sub-cycled electron must reflect cleanly back past 0.25 * z_mirror"
    assert max_n_sub_seen >= 12  # omega_ce_max * dt = 2.5 -> ceil(2.5 / 0.2) = 13 substeps near mirror
    assert b_at_turn_sub == pytest.approx(b_mirror_exact, rel=0.01)
    assert max_mu_rel_err_sub < 0.01
    assert max_ke_rel_err_sub < 1.0e-11

    # --- Unsubcycled single-step standard Boris comparison at identical outer dt ---
    r_b = np.array([r0])
    z_b = np.array([0.0])
    vr_b = np.array([v_perp0])
    vt_b = np.array([0.0])
    vz_b = np.array([v_par0])

    max_mu_rel_err_boris = 0.0
    b_at_turn_boris = 0.0
    z_max_boris = 0.0
    r_min_mirror_boris = float("inf")
    r_max_mirror_boris = 0.0
    for _ in range(n_steps):
        br, bz = b_fn(r_b, z_b)
        vr_b, vt_b, vz_b = kernels.boris_push(
            vr_b, vt_b, vz_b, zeros, zeros, br, bz, -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG, dt
        )
        r_b, z_b, vr_b, vt_b, _, _ = kernels.advance_positions(r_b, z_b, vr_b, vt_b, vz_b, dt)
        br, bz = b_fn(r_b, z_b)
        if float(z_b[0]) > z_max_boris:
            z_max_boris = float(z_b[0])
            b_at_turn_boris = float(np.hypot(br[0], bz[0]))
        if float(z_b[0]) > 0.9 * z_mirror_exact:
            r_min_mirror_boris = min(r_min_mirror_boris, float(r_b[0]))
            r_max_mirror_boris = max(r_max_mirror_boris, float(r_b[0]))
        mu_now = float(magnetic_moment_j_per_t(vr_b, vt_b, vz_b, br, bz, ELECTRON_MASS_KG)[0])
        max_mu_rel_err_boris = max(max_mu_rel_err_boris, abs(mu_now / mu0 - 1.0))
        if float(z_b[0]) > 2.0 * z_mirror_exact or (
            float(vz_b[0]) < 0.0 and float(z_b[0]) < 0.25 * z_mirror_exact
        ):
            break

    mirror_dr_sub = r_max_mirror_sub - r_min_mirror_sub
    mirror_dr_boris = r_max_mirror_boris - r_min_mirror_boris

    # Unsubcycled Boris violates the 1% mu-conservation gate, degrades turning-point B accuracy,
    # and inflates the mirror-throat gyro-diameter by > 20%.
    assert max_mu_rel_err_boris > 0.01
    assert max_mu_rel_err_boris > 1.5 * max_mu_rel_err_sub
    assert abs(b_at_turn_boris - b_mirror_exact) > 3.0 * abs(b_at_turn_sub - b_mirror_exact)
    assert mirror_dr_boris / mirror_dr_sub > 1.20


def test_magnetic_mirror_grid_subcycled_conserves_mu() -> None:
    """Verify subcycled_curved_b_push with a Grid2D bilinear B-map also reflects and conserves mu < 1%."""

    geom = ChannelGeometry(
        bore_radius_m=4.0e-3,
        z_min_m=-5.0e-3,
        z_max_m=30.0e-3,
        cone_start_z_m=30.0e-3,
        exit_radius_m=4.0e-3,
    )
    grid = Grid2D(geom, radial_cells=32, axial_cells=140)
    b0 = 0.1
    length_m = 0.02
    b_r_grid, b_z_grid = _mirror_grid_arrays(grid, b0, length_m)
    b_fn = _mirror_field_fn(b0, length_m)

    speed = _speed_from_ev(5.0)
    alpha0 = pi / 4.0
    v_perp0 = speed * sin(alpha0)
    v_par0 = speed * cos(alpha0)
    b_mirror_exact = b0 / (sin(alpha0) ** 2)
    z_mirror_exact = length_m
    rho_l0 = v_perp0 / (ELEMENTARY_CHARGE_C * b0 / ELECTRON_MASS_KG)
    dt = 2.5 / (ELEMENTARY_CHARGE_C * b_mirror_exact / ELECTRON_MASS_KG)

    r = np.array([rho_l0])
    z = np.array([0.0])
    vr = np.array([0.0])
    vt = np.array([v_perp0])
    vz = np.array([v_par0])
    zeros = np.zeros(1)
    cfg = MagnetizedPusherConfig(mode="subcycled", max_sub_omega_ce_dt=0.2, max_substeps=16)

    br0, bz0 = b_fn(r, z)
    mu0 = float(magnetic_moment_j_per_t(vr, vt, vz, br0, bz0, ELECTRON_MASS_KG)[0])
    z_max = 0.0
    max_mu_err = 0.0
    reflected = False
    for _ in range(1200):
        res = subcycled_curved_b_push(
            r,
            z,
            vr,
            vt,
            vz,
            zeros,
            zeros,
            -ELEMENTARY_CHARGE_C,
            ELECTRON_MASS_KG,
            dt,
            grid=grid,
            b_r_t=b_r_grid,
            b_z_t=b_z_grid,
            config=cfg,
        )
        r, z, vr, vt, vz = res.r_m, res.z_m, res.vr_m_per_s, res.vt_m_per_s, res.vz_m_per_s
        z_max = max(z_max, float(z[0]))
        br, bz = b_fn(r, z)
        mu_now = float(magnetic_moment_j_per_t(vr, vt, vz, br, bz, ELECTRON_MASS_KG)[0])
        max_mu_err = max(max_mu_err, abs(mu_now / mu0 - 1.0))
        if float(vz[0]) < 0.0 and float(z[0]) < 0.25 * z_mirror_exact:
            reflected = True
            break

    assert reflected
    assert z_max == pytest.approx(z_mirror_exact, rel=0.01)
    assert max_mu_err < 0.01


def test_compute_substep_counts_clamping() -> None:
    cfg = MagnetizedPusherConfig(mode="subcycled", max_sub_omega_ce_dt=0.2, max_substeps=16)
    omega_unit = ELEMENTARY_CHARGE_C / ELECTRON_MASS_KG
    dt = 1.0 / omega_unit  # so omega_ce * dt == |B| (non-relativistic)
    bz = np.array([0.0, 0.05, 0.2, 0.21, 2.5, 10.0])
    zeros = np.zeros_like(bz)
    n_sub = compute_substep_counts(
        zeros, bz, zeros, zeros, zeros, -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG, dt, cfg
    )
    assert n_sub.tolist() == [1, 1, 1, 2, 13, 16]


def test_push_magnetized_mode_dispatch() -> None:
    """Verify push_magnetized dispatches cleanly across 'boris', 'exact_angle', and 'subcycled'."""

    b_fn = _mirror_field_fn(0.2, 0.02)
    r0 = np.array([1.0e-3, 2.0e-3])
    z0 = np.array([0.0, 1.5e-2])
    vr0 = np.array([1.0e6, -5.0e5])
    vt0 = np.array([5.0e5, 8.0e5])
    vz0 = np.array([8.0e5, 4.0e5])
    zeros = np.zeros(2)
    dt = 2.0 / (ELEMENTARY_CHARGE_C * 0.2 / ELECTRON_MASS_KG)

    res_boris = push_magnetized(
        r0, z0, vr0, vt0, vz0, zeros, zeros, -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG, dt,
        b_field_fn=b_fn, config=MagnetizedPusherConfig(mode="boris"),
    )
    res_exact = push_magnetized(
        r0, z0, vr0, vt0, vz0, zeros, zeros, -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG, dt,
        b_field_fn=b_fn, config=MagnetizedPusherConfig(mode="exact_angle"),
    )
    res_sub = push_magnetized(
        r0, z0, vr0, vt0, vz0, zeros, zeros, -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG, dt,
        b_field_fn=b_fn, config=MagnetizedPusherConfig(mode="subcycled"),
    )

    assert res_boris.n_sub.tolist() == [1, 1]
    assert res_exact.n_sub.tolist() == [1, 1]
    assert int(res_sub.n_sub[0]) >= 10 and int(res_sub.n_sub[1]) > int(res_sub.n_sub[0])
    # All three preserve kinetic energy when E = 0
    v2_0 = vr0**2 + vt0**2 + vz0**2
    for res in (res_boris, res_exact, res_sub):
        v2_1 = res.vr_m_per_s**2 + res.vt_m_per_s**2 + res.vz_m_per_s**2
        assert np.allclose(v2_1, v2_0, rtol=1.0e-12)


@pytest.mark.skipif(not _warp_available(), reason="NVIDIA Warp unavailable")
def test_warp_cpu_exact_angle_and_subcycled_parity() -> None:
    """Verify Warp device functions & kernels on Warp CPU match NumPy CPU to float64 roundoff."""

    rng = np.random.default_rng(42)
    count = 512

    # 1) exact_angle_boris_wp via exact_angle_boris_kernel
    vx = rng.standard_normal(count) * 2.5e6
    vy = rng.standard_normal(count) * 2.5e6
    vz = rng.standard_normal(count) * 2.5e6
    ex = rng.standard_normal(count) * 3.0e4
    ez = rng.standard_normal(count) * 3.0e4
    bx = rng.standard_normal(count) * 0.25
    bz = rng.standard_normal(count) * 0.25
    # Include zero-B and near-pi edge cases explicitly
    bx[0], bz[0] = 0.0, 0.0
    bx[1], bz[1] = 0.0, 0.3
    dt = 2.5 / (ELEMENTARY_CHARGE_C * 0.3 / ELECTRON_MASS_KG)

    cpu_vx, cpu_vy, cpu_vz = exact_angle_boris_push(
        vx, vy, vz, ex, ez, bx, bz, -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG, dt
    )
    wp_vx, wp_vy, wp_vz = run_exact_angle_boris_warp(
        vx, vy, vz, ex, ez, bx, bz, -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG, dt, device="cpu"
    )
    scale_v = float(np.max(np.abs(np.concatenate([cpu_vx, cpu_vy, cpu_vz]))))
    assert np.max(np.abs(wp_vx - cpu_vx)) <= 1.0e-13 * scale_v
    assert np.max(np.abs(wp_vy - cpu_vy)) <= 1.0e-13 * scale_v
    assert np.max(np.abs(wp_vz - cpu_vz)) <= 1.0e-13 * scale_v

    # 2) subcycled_push_kernel in curved mirror field across heterogeneous n_sub = 1..16
    geom = ChannelGeometry(
        bore_radius_m=4.0e-3,
        z_min_m=-5.0e-3,
        z_max_m=30.0e-3,
        cone_start_z_m=30.0e-3,
        exit_radius_m=4.0e-3,
    )
    grid = Grid2D(geom, radial_cells=24, axial_cells=100)
    b_r_grid, b_z_grid = _mirror_grid_arrays(grid, 0.1, 0.02)

    r0 = rng.uniform(0.0, 3.5e-3, size=count)
    z0 = rng.uniform(-4.0e-3, 28.0e-3, size=count)
    vr0 = rng.standard_normal(count) * 1.5e6
    vt0 = rng.standard_normal(count) * 1.5e6
    vz0 = rng.standard_normal(count) * 1.5e6
    er0 = rng.standard_normal(count) * 1.0e4
    ez0 = rng.standard_normal(count) * 1.0e4
    alive = np.ones(count, dtype=np.int32)
    alive[::17] = 0  # include dead slots to verify untouched

    cfg = MagnetizedPusherConfig(mode="subcycled", max_sub_omega_ce_dt=0.2, max_substeps=16)
    dt_sub_test = 3.0 / (ELEMENTARY_CHARGE_C * 0.25 / ELECTRON_MASS_KG)

    wp_res = run_subcycled_push_warp(
        r0,
        z0,
        vr0,
        vt0,
        vz0,
        er0,
        ez0,
        grid,
        b_r_grid,
        b_z_grid,
        -ELEMENTARY_CHARGE_C,
        ELECTRON_MASS_KG,
        dt_sub_test,
        config=cfg,
        alive=alive,
        device="cpu",
    )

    live_mask = alive != 0
    cpu_res = subcycled_curved_b_push(
        r0[live_mask],
        z0[live_mask],
        vr0[live_mask],
        vt0[live_mask],
        vz0[live_mask],
        er0[live_mask],
        ez0[live_mask],
        -ELEMENTARY_CHARGE_C,
        ELECTRON_MASS_KG,
        dt_sub_test,
        grid=grid,
        b_r_t=b_r_grid,
        b_z_t=b_z_grid,
        config=cfg,
    )

    assert np.array_equal(wp_res.n_sub[live_mask], cpu_res.n_sub)
    assert np.all(wp_res.n_sub[~live_mask] == 0)
    assert np.array_equal(wp_res.r_m[~live_mask], r0[~live_mask])
    assert np.array_equal(wp_res.z_m[~live_mask], z0[~live_mask])
    assert int(cpu_res.n_sub.min()) < int(cpu_res.n_sub.max())  # adaptive range exercised

    assert np.max(np.abs(wp_res.r_m[live_mask] - cpu_res.r_m)) <= 1.0e-13
    assert np.max(np.abs(wp_res.z_m[live_mask] - cpu_res.z_m)) <= 1.0e-13
    v_scale = float(np.max(np.abs(np.concatenate([cpu_res.vr_m_per_s, cpu_res.vt_m_per_s, cpu_res.vz_m_per_s]))))
    assert np.max(np.abs(wp_res.vr_m_per_s[live_mask] - cpu_res.vr_m_per_s)) <= 1.0e-12 * v_scale
    assert np.max(np.abs(wp_res.vt_m_per_s[live_mask] - cpu_res.vt_m_per_s)) <= 1.0e-12 * v_scale
    assert np.max(np.abs(wp_res.vz_m_per_s[live_mask] - cpu_res.vz_m_per_s)) <= 1.0e-12 * v_scale


@pytest.mark.skipif(not _warp_cuda_available(), reason="CUDA Warp unavailable")
def test_cuda_warp_exact_angle_and_subcycled_parity() -> None:
    """Compare CUDA Warp exact_angle_boris_wp and subcycled_push_kernel against CPU reference."""

    rng = np.random.default_rng(123)
    count = 1024

    vx = rng.standard_normal(count) * 2.5e6
    vy = rng.standard_normal(count) * 2.5e6
    vz = rng.standard_normal(count) * 2.5e6
    ex = rng.standard_normal(count) * 3.0e4
    ez = rng.standard_normal(count) * 3.0e4
    bx = rng.standard_normal(count) * 0.25
    bz = rng.standard_normal(count) * 0.25
    bx[0], bz[0] = 0.0, 0.0
    dt = 2.5 / (ELEMENTARY_CHARGE_C * 0.3 / ELECTRON_MASS_KG)

    cpu_vx, cpu_vy, cpu_vz = exact_angle_boris_push(
        vx, vy, vz, ex, ez, bx, bz, -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG, dt
    )
    gpu_vx, gpu_vy, gpu_vz = run_exact_angle_boris_warp(
        vx, vy, vz, ex, ez, bx, bz, -ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG, dt, device="cuda:0"
    )
    scale_v = float(np.max(np.abs(np.concatenate([cpu_vx, cpu_vy, cpu_vz]))))
    assert np.max(np.abs(gpu_vx - cpu_vx)) <= 1.0e-13 * scale_v
    assert np.max(np.abs(gpu_vy - cpu_vy)) <= 1.0e-13 * scale_v
    assert np.max(np.abs(gpu_vz - cpu_vz)) <= 1.0e-13 * scale_v

    geom = ChannelGeometry(
        bore_radius_m=4.0e-3,
        z_min_m=-5.0e-3,
        z_max_m=30.0e-3,
        cone_start_z_m=30.0e-3,
        exit_radius_m=4.0e-3,
    )
    grid = Grid2D(geom, radial_cells=24, axial_cells=100)
    b_r_grid, b_z_grid = _mirror_grid_arrays(grid, 0.1, 0.02)

    r0 = rng.uniform(0.0, 3.5e-3, size=count)
    z0 = rng.uniform(-4.0e-3, 28.0e-3, size=count)
    vr0 = rng.standard_normal(count) * 1.5e6
    vt0 = rng.standard_normal(count) * 1.5e6
    vz0 = rng.standard_normal(count) * 1.5e6
    er0 = rng.standard_normal(count) * 1.0e4
    ez0 = rng.standard_normal(count) * 1.0e4
    cfg = MagnetizedPusherConfig(mode="subcycled", max_sub_omega_ce_dt=0.2, max_substeps=16)
    dt_sub_test = 3.0 / (ELEMENTARY_CHARGE_C * 0.25 / ELECTRON_MASS_KG)

    cpu_res = subcycled_curved_b_push(
        r0,
        z0,
        vr0,
        vt0,
        vz0,
        er0,
        ez0,
        -ELEMENTARY_CHARGE_C,
        ELECTRON_MASS_KG,
        dt_sub_test,
        grid=grid,
        b_r_t=b_r_grid,
        b_z_t=b_z_grid,
        config=cfg,
    )
    gpu_res = run_subcycled_push_warp(
        r0,
        z0,
        vr0,
        vt0,
        vz0,
        er0,
        ez0,
        grid,
        b_r_grid,
        b_z_grid,
        -ELEMENTARY_CHARGE_C,
        ELECTRON_MASS_KG,
        dt_sub_test,
        config=cfg,
        device="cuda:0",
    )

    assert np.array_equal(gpu_res.n_sub, cpu_res.n_sub)
    assert np.max(np.abs(gpu_res.r_m - cpu_res.r_m)) <= 1.0e-13
    assert np.max(np.abs(gpu_res.z_m - cpu_res.z_m)) <= 1.0e-13
    v_scale = float(np.max(np.abs(np.concatenate([cpu_res.vr_m_per_s, cpu_res.vt_m_per_s, cpu_res.vz_m_per_s]))))
    assert np.max(np.abs(gpu_res.vr_m_per_s - cpu_res.vr_m_per_s)) <= 1.0e-12 * v_scale
    assert np.max(np.abs(gpu_res.vt_m_per_s - cpu_res.vt_m_per_s)) <= 1.0e-12 * v_scale
    assert np.max(np.abs(gpu_res.vz_m_per_s - cpu_res.vz_m_per_s)) <= 1.0e-12 * v_scale
