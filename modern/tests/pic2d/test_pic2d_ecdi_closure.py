"""CPU-only unit and Warp-CPU parity tests for the local ECDI anomalous transport closure."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cft_revival.pic2d.ecdi_closure import (
    ECDI_PARAM_COUNT,
    LocalECDIConfig,
    compute_local_ecdi_alpha_cpu,
    compute_local_ecdi_alpha_from_charge_cpu,
    sample_local_alpha_bilinear_cpu,
)
from cft_revival.pic2d.models import (
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_PER_M,
    EV_J,
    XENON_MASS_KG,
    PIC2DValidationError,
)

try:
    import warp as wp
except (ImportError, RuntimeError):  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

if wp is not None:
    from cft_revival.pic2d.ecdi_closure import (
        WarpLocalECDIStage,
        ecdi_params_array,
        sample_local_alpha_bilinear,
    )

    F64 = wp.float64

    @wp.kernel
    def _test_sample_alpha_kernel(
        alpha_node: wp.array(dtype=F64),
        nr: int,
        nz: int,
        dr: F64,
        dz: F64,
        z_min: F64,
        rp: wp.array(dtype=F64),
        zp: wp.array(dtype=F64),
        out: wp.array(dtype=F64),
    ):
        p = wp.tid()
        out[p] = sample_local_alpha_bilinear(
            alpha_node, nr, nz, dr, dz, z_min, rp[p], zp[p]
        )


# ------------------------------------------------------------------ config


def test_local_ecdi_config_defaults_and_roundtrip() -> None:
    cfg = LocalECDIConfig()
    assert cfg.enabled is False
    assert cfg.c_ecdi == pytest.approx(0.08)
    assert cfg.mach_saturation == pytest.approx(0.1)
    assert cfg.alpha_min == pytest.approx(1.0e-3)
    assert cfg.alpha_max == pytest.approx(0.50)
    assert cfg.min_density_per_m3 == pytest.approx(1.0e15)
    assert cfg.min_b_t == pytest.approx(1.0e-3)
    assert cfg.cusp_mirror_suppression == pytest.approx(1.0)
    assert cfg.reference_te_ev == pytest.approx(10.0)
    assert cfg.relaxation_factor == pytest.approx(0.2)
    assert cfg.update_interval_steps == 10

    assert LocalECDIConfig.from_dict(cfg.to_dict()) == cfg

    custom = LocalECDIConfig(
        enabled=True,
        c_ecdi=0.12,
        mach_saturation=0.25,
        alpha_min=2.0e-3,
        alpha_max=0.40,
        min_density_per_m3=5.0e14,
        min_b_t=5.0e-4,
        cusp_mirror_suppression=1.5,
        reference_te_ev=15.0,
        relaxation_factor=0.35,
        update_interval_steps=4,
    )
    assert LocalECDIConfig.from_dict(custom.to_dict()) == custom
    assert LocalECDIConfig.from_dict({"enabled": True, "c_ecdi": 0.1}) == LocalECDIConfig(
        enabled=True, c_ecdi=0.1
    )

    with pytest.raises(AttributeError):
        cfg.c_ecdi = 0.2  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"enabled": 1},
        {"c_ecdi": -0.01},
        {"c_ecdi": float("nan")},
        {"c_ecdi": float("inf")},
        {"c_ecdi": True},
        {"mach_saturation": -0.1},
        {"alpha_min": -1.0e-3},
        {"alpha_max": 0.0},
        {"alpha_min": 0.2, "alpha_max": 0.1},
        {"min_density_per_m3": 0.0},
        {"min_density_per_m3": -1.0e15},
        {"min_b_t": 0.0},
        {"min_b_t": -1.0e-3},
        {"cusp_mirror_suppression": -0.5},
        {"reference_te_ev": 0.0},
        {"reference_te_ev": -5.0},
        {"relaxation_factor": 0.0},
        {"relaxation_factor": -0.1},
        {"relaxation_factor": 1.01},
        {"update_interval_steps": 0},
        {"update_interval_steps": -2},
        {"update_interval_steps": 1.5},
        {"update_interval_steps": True},
    ],
)
def test_local_ecdi_config_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(PIC2DValidationError):
        LocalECDIConfig(**kwargs)  # type: ignore[arg-type]


def test_local_ecdi_config_from_dict_rejects_bad_input() -> None:
    with pytest.raises(PIC2DValidationError):
        LocalECDIConfig.from_dict(["not", "a", "mapping"])  # type: ignore[arg-type]
    with pytest.raises(PIC2DValidationError):
        LocalECDIConfig.from_dict({"unknown_key": 1.0})


# ------------------------------------------------------------------ analytical physics


def test_lafleur_baalrud_chabert_exact_analytical_and_scalings() -> None:
    cfg = LocalECDIConfig(
        enabled=True,
        c_ecdi=0.08,
        mach_saturation=0.1,
        alpha_min=1.0e-5,
        alpha_max=10.0,
        reference_te_ev=10.0,
    )

    # 1. Exact analytical check at a clean perpendicular E x B operating point
    n_e0 = 1.0e17
    b_z0 = 0.05
    e_r0 = 2.0e3
    te0 = 10.0

    alpha = compute_local_ecdi_alpha_cpu(
        np.array([n_e0]),
        np.array([e_r0]),
        np.array([0.0]),
        np.array([0.0]),
        np.array([b_z0]),
        config=cfg,
        ion_mass_kg=XENON_MASS_KG,
        t_e_ev=te0,
    )

    c_s = math.sqrt(EV_J * te0 / XENON_MASS_KG)
    v_d = e_r0 / b_z0
    mach = v_d / c_s
    omega_pi = math.sqrt(n_e0 * ELEMENTARY_CHARGE_C**2 / (EPSILON_0_F_PER_M * XENON_MASS_KG))
    omega_ce = ELEMENTARY_CHARGE_C * b_z0 / ELECTRON_MASS_KG
    expected = cfg.c_ecdi * omega_pi * (mach / (1.0 + cfg.mach_saturation * mach)) / omega_ce
    assert alpha[0] == pytest.approx(expected, rel=1.0e-14, abs=0.0)

    # 2. Density scaling: alpha ~ sqrt(n_e)
    densities = np.array([1.0e16, 4.0e16, 9.0e16, 1.6e17])
    alpha_n = compute_local_ecdi_alpha_cpu(
        densities,
        np.full_like(densities, e_r0),
        np.zeros_like(densities),
        np.zeros_like(densities),
        np.full_like(densities, b_z0),
        config=cfg,
    )
    np.testing.assert_allclose(alpha_n / alpha_n[0], np.sqrt(densities / densities[0]), rtol=1e-13)

    # 3. Mach dependence: M / (1 + mach_saturation * M) across low and high Mach
    e_perp_vals = np.array([50.0, 200.0, 2.0e3, 2.0e4, 2.0e5])
    alpha_m = compute_local_ecdi_alpha_cpu(
        np.full_like(e_perp_vals, n_e0),
        e_perp_vals,
        np.zeros_like(e_perp_vals),
        np.zeros_like(e_perp_vals),
        np.full_like(e_perp_vals, b_z0),
        config=cfg,
    )
    mach_vals = (e_perp_vals / b_z0) / c_s
    sat_ratio = (mach_vals / (1.0 + cfg.mach_saturation * mach_vals)) / (
        mach_vals[0] / (1.0 + cfg.mach_saturation * mach_vals[0])
    )
    np.testing.assert_allclose(alpha_m / alpha_m[0], sat_ratio, rtol=1e-13)

    # 4. Cyclotron 1 / B scaling at fixed drift speed v_d = E_perp / B
    b_vals = np.array([0.02, 0.04, 0.08, 0.20])
    v_d_const = 4.0e4
    alpha_b = compute_local_ecdi_alpha_cpu(
        np.full_like(b_vals, n_e0),
        v_d_const * b_vals,
        np.zeros_like(b_vals),
        np.zeros_like(b_vals),
        b_vals,
        config=cfg,
    )
    np.testing.assert_allclose(alpha_b / alpha_b[0], b_vals[0] / b_vals, rtol=1e-13)

    # 5. Clamping at [alpha_min, alpha_max]
    cfg_tight = LocalECDIConfig(alpha_min=5.0e-3, alpha_max=0.25)
    alpha_clamped = compute_local_ecdi_alpha_cpu(
        np.array([1.0e15, 1.0e20]),
        np.array([1.0, 1.0e6]),
        np.array([0.0, 0.0]),
        np.array([0.0, 0.0]),
        np.array([0.5, 0.005]),
        config=cfg_tight,
    )
    assert alpha_clamped[0] == pytest.approx(cfg_tight.alpha_min, rel=0.0, abs=1e-15)
    assert alpha_clamped[1] == pytest.approx(cfg_tight.alpha_max, rel=0.0, abs=1e-15)


def test_spatially_varying_te_and_floor_and_2d_shape() -> None:
    cfg = LocalECDIConfig(alpha_min=1.0e-5, alpha_max=5.0, reference_te_ev=10.0)
    shape = (3, 4)
    n_e = np.full(shape, 5.0e16)
    e_r = np.full(shape, 1.0e3)
    e_z = np.zeros(shape)
    b_r = np.zeros(shape)
    b_z = np.full(shape, 0.05)

    # Below-floor Te (0.0 and 0.2 eV) must behave identically to 0.5 eV
    te_low = np.full(shape, 0.2)
    te_floor = np.full(shape, 0.5)
    te_high = np.full(shape, 20.0)

    a_low = compute_local_ecdi_alpha_cpu(n_e, e_r, e_z, b_r, b_z, config=cfg, t_e_ev=te_low)
    a_floor = compute_local_ecdi_alpha_cpu(n_e, e_r, e_z, b_r, b_z, config=cfg, t_e_ev=te_floor)
    a_high = compute_local_ecdi_alpha_cpu(n_e, e_r, e_z, b_r, b_z, config=cfg, t_e_ev=te_high)

    assert a_low.shape == shape
    np.testing.assert_allclose(a_low, a_floor, rtol=0.0, atol=1e-15)
    # Higher Te -> larger c_s -> smaller Mach -> smaller alpha
    assert np.all(a_high < a_floor)


def test_cusp_mirror_suppression_alignment() -> None:
    n_e = np.array([1.0e18, 1.0e18, 1.0e18, 1.0e18])
    # Tilted B vector of magnitude 0.03 T at 35 deg
    phi_b = math.radians(35.0)
    b_mag = 0.03
    b_r = np.full_like(n_e, b_mag * math.cos(phi_b))
    b_z = np.full_like(n_e, b_mag * math.sin(phi_b))

    # Parallel (0 deg, 180 deg), intermediate (30 deg), perpendicular (90 deg)
    angles = np.array([0.0, math.pi, math.radians(30.0), 0.5 * math.pi])
    e_mag = 5.0e3
    e_r = e_mag * np.cos(phi_b + angles)
    e_z = e_mag * np.sin(phi_b + angles)

    cfg = LocalECDIConfig(alpha_min=1.0e-3, alpha_max=0.50, cusp_mirror_suppression=1.0)
    alpha = compute_local_ecdi_alpha_cpu(n_e, e_r, e_z, b_r, b_z, config=cfg)

    # Parallel and anti-parallel E || B shut off to alpha_min
    assert alpha[0] == pytest.approx(cfg.alpha_min, abs=1e-15)
    assert alpha[1] == pytest.approx(cfg.alpha_min, abs=1e-15)
    # Perpendicular E perp B gives the maximum alpha; intermediate lies strictly between
    assert cfg.alpha_min < alpha[2] < alpha[3] < cfg.alpha_max

    # Hold E_perp constant while varying theta_EB to isolate pure sin(theta)^p scaling
    thetas = np.array([math.radians(15.0), math.radians(30.0), math.radians(60.0), 0.5 * math.pi])
    e_perp_const = 1.5e3
    e_par = e_perp_const / np.tan(thetas)
    # Align B along z: E_r = E_perp, E_z = E_par
    for p_exp in (0.0, 0.5, 1.0, 2.0):
        cfg_p = LocalECDIConfig(
            alpha_min=1.0e-6,
            alpha_max=10.0,
            cusp_mirror_suppression=p_exp,
        )
        a_p = compute_local_ecdi_alpha_cpu(
            np.full_like(thetas, 1.0e17),
            np.full_like(thetas, e_perp_const),
            e_par,
            np.zeros_like(thetas),
            np.full_like(thetas, 0.05),
            config=cfg_p,
        )
        expected_ratio = np.sin(thetas) ** p_exp
        np.testing.assert_allclose(a_p / a_p[-1], expected_ratio, rtol=1e-13, atol=1e-14)


def test_low_density_low_b_and_zero_field_floor_safety() -> None:
    cfg = LocalECDIConfig(
        alpha_min=1.5e-3,
        alpha_max=0.50,
        min_density_per_m3=1.0e15,
        min_b_t=1.0e-3,
    )
    n_e = np.array([0.0, -1.0e16, 5.0e14, 1.0e17, 1.0e17, 1.0e17, 0.0])
    e_r = np.array([0.0, 1.0e4, 1.0e4, 1.0e4, 1.0e4, 0.0, 1.0e-20])
    e_z = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    b_r = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    b_z = np.array([0.0, 0.05, 0.05, 0.0, 5.0e-4, 0.05, 0.0])

    alpha = compute_local_ecdi_alpha_cpu(n_e, e_r, e_z, b_r, b_z, config=cfg)
    assert np.all(np.isfinite(alpha))
    np.testing.assert_allclose(alpha, cfg.alpha_min, rtol=0.0, atol=1e-15)


def test_ema_relaxation_convergence() -> None:
    cfg = LocalECDIConfig(
        alpha_min=1.0e-3,
        alpha_max=0.50,
        relaxation_factor=0.2,
    )
    n_e = np.array([1.0e17, 2.0e16, 0.0])
    e_r = np.array([4.0e3, 1.0e3, 0.0])
    e_z = np.array([0.0, 5.0e2, 0.0])
    b_r = np.array([0.0, 0.02, 0.0])
    b_z = np.array([0.05, 0.04, 0.0])

    alpha_target = compute_local_ecdi_alpha_cpu(n_e, e_r, e_z, b_r, b_z, config=cfg)
    assert alpha_target[0] > cfg.alpha_min

    alpha_curr = np.full_like(n_e, cfg.alpha_min)
    for step in range(1, 26):
        alpha_curr = compute_local_ecdi_alpha_cpu(
            n_e, e_r, e_z, b_r, b_z, config=cfg, alpha_prev=alpha_curr
        )
        decay = (1.0 - cfg.relaxation_factor) ** step
        expected = alpha_target + decay * (cfg.alpha_min - alpha_target)
        np.testing.assert_allclose(alpha_curr, expected, rtol=1e-13, atol=1e-15)

    # relaxation_factor == 1.0 jumps immediately to alpha_target
    cfg_instant = LocalECDIConfig(alpha_min=1.0e-3, alpha_max=0.50, relaxation_factor=1.0)
    alpha_jump = compute_local_ecdi_alpha_cpu(
        n_e, e_r, e_z, b_r, b_z, config=cfg_instant, alpha_prev=np.full_like(n_e, 0.42)
    )
    np.testing.assert_allclose(alpha_jump, alpha_target, rtol=1e-14, atol=1e-15)


def test_from_charge_wrapper_matches_density_api() -> None:
    cfg = LocalECDIConfig(alpha_min=1.0e-3, alpha_max=0.50)
    n_e = np.array([0.0, 5.0e16, 2.0e17, 1.0e18])
    node_vol = np.array([1.0e-9, 2.5e-10, 4.0e-10, 1.5e-10])
    inv_vol = np.array([0.0, 1.0 / node_vol[1], 1.0 / node_vol[2], 1.0 / node_vol[3]])
    # Negative electron charge deposited on nodes
    q_e = -n_e * ELEMENTARY_CHARGE_C * node_vol
    e_r = np.array([0.0, 1.5e3, 3.0e3, 5.0e3])
    e_z = np.array([0.0, 2.0e2, -5.0e2, 0.0])
    b_r = np.array([0.0, 0.01, 0.03, 0.0])
    b_z = np.array([0.05, 0.05, 0.04, 0.08])

    a_density = compute_local_ecdi_alpha_cpu(n_e, e_r, e_z, b_r, b_z, config=cfg)
    a_charge = compute_local_ecdi_alpha_from_charge_cpu(
        q_e, inv_vol, e_r, e_z, b_r, b_z, config=cfg
    )
    np.testing.assert_allclose(a_charge, a_density, rtol=1e-14, atol=1e-15)


# ------------------------------------------------------------------ Warp CPU parity


@pytest.mark.skipif(wp is None, reason="NVIDIA Warp not installed")
@pytest.mark.parametrize("cusp_exp", [0.0, 0.5, 1.0, 2.0])
def test_warp_cpu_vs_numpy_parity_and_summary(cusp_exp: float) -> None:
    nr, nz = 6, 12
    node_count = (nr + 1) * (nz + 1)
    rng = np.random.default_rng(2026)

    # Synthetic mesh with plasma interior, wall/non-plasma nodes, cusp-aligned nodes,
    # magnetic null nodes, low-density nodes, and saturating high-E nodes.
    plasma_mask = np.ones((nr + 1, nz + 1), dtype=np.int32)
    plasma_mask[-1, :] = 0  # outer wall non-plasma
    plasma_mask[:, 0] = 0   # anode boundary non-plasma
    plasma_flat = plasma_mask.ravel()

    node_vol = rng.uniform(1.0e-10, 5.0e-10, size=node_count)
    inv_vol = np.where(plasma_flat != 0, 1.0 / node_vol, 0.0)
    n_e = np.where(plasma_flat != 0, 10.0 ** rng.uniform(14.5, 19.5, size=node_count), 0.0)
    q_e = -n_e * ELEMENTARY_CHARGE_C * node_vol

    b_r = rng.uniform(-0.04, 0.04, size=node_count)
    b_z = rng.uniform(-0.04, 0.04, size=node_count)
    e_r = rng.uniform(-1.5e4, 1.5e4, size=node_count)
    e_z = rng.uniform(-1.5e4, 1.5e4, size=node_count)

    # Inject exact edge cases on known plasma indices
    plasma_indices = np.flatnonzero(plasma_flat)
    # Parallel cusp node (E || B)
    idx_par = plasma_indices[0]
    b_r[idx_par], b_z[idx_par] = 0.03, 0.04
    e_r[idx_par], e_z[idx_par] = 3.0e3, 4.0e3
    n_e[idx_par] = 1.0e17
    q_e[idx_par] = -n_e[idx_par] * ELEMENTARY_CHARGE_C * node_vol[idx_par]
    # Magnetic null node (B == 0)
    idx_null = plasma_indices[1]
    b_r[idx_null], b_z[idx_null] = 0.0, 0.0
    # Zero electric field node
    idx_zero_e = plasma_indices[2]
    e_r[idx_zero_e], e_z[idx_zero_e] = 0.0, 0.0

    cfg = LocalECDIConfig(
        enabled=True,
        c_ecdi=0.08,
        mach_saturation=0.1,
        alpha_min=1.0e-3,
        alpha_max=0.50,
        cusp_mirror_suppression=cusp_exp,
        reference_te_ev=12.0,
        relaxation_factor=0.2,
    )

    params_dev = ecdi_params_array(cfg, XENON_MASS_KG, device="cpu")
    assert params_dev.shape == (ECDI_PARAM_COUNT,)

    stage = WarpLocalECDIStage(
        cfg,
        node_count,
        device="cpu",
        ion_mass_kg=XENON_MASS_KG,
        plasma_node_mask=plasma_flat,
    )
    # Initial state must equal alpha_min everywhere
    np.testing.assert_allclose(stage.d_alpha_node.numpy(), cfg.alpha_min, rtol=0.0, atol=1e-15)

    d_q_e = wp.array(q_e, dtype=wp.float64, device="cpu")
    d_inv_vol = wp.array(inv_vol, dtype=wp.float64, device="cpu")
    d_e_r = wp.array(e_r, dtype=wp.float64, device="cpu")
    d_e_z = wp.array(e_z, dtype=wp.float64, device="cpu")
    d_b_r = wp.array(b_r, dtype=wp.float64, device="cpu")
    d_b_z = wp.array(b_z, dtype=wp.float64, device="cpu")
    d_plasma = wp.array(plasma_flat, dtype=wp.int32, device="cpu")

    # 1. Direct init (do_relax=False)
    stage.launch(d_q_e, d_inv_vol, d_e_r, d_e_z, d_b_r, d_b_z, d_plasma, do_relax=False)
    wp.synchronize_device("cpu")
    alpha_warp_init = stage.d_alpha_node.numpy()
    alpha_cpu_init = compute_local_ecdi_alpha_from_charge_cpu(
        q_e, inv_vol, e_r, e_z, b_r, b_z, config=cfg, ion_mass_kg=XENON_MASS_KG
    )
    interior_mask = (alpha_cpu_init > cfg.alpha_min) & (alpha_cpu_init < cfg.alpha_max)
    assert int(np.count_nonzero(interior_mask)) >= 10
    assert np.max(np.abs(alpha_warp_init - alpha_cpu_init)) < 1.0e-12

    # 2. EMA updates (do_relax=True) with perturbed E-field across 3 steps
    alpha_cpu = alpha_cpu_init.copy()
    for scale in (1.5, 0.4, 2.2):
        e_r_step = e_r * scale
        e_z_step = e_z * (2.0 - 0.3 * scale)
        d_e_r_step = wp.array(e_r_step, dtype=wp.float64, device="cpu")
        d_e_z_step = wp.array(e_z_step, dtype=wp.float64, device="cpu")

        stage.launch(
            d_q_e, d_inv_vol, d_e_r_step, d_e_z_step, d_b_r, d_b_z, d_plasma, do_relax=True
        )
        wp.synchronize_device("cpu")
        alpha_cpu = compute_local_ecdi_alpha_from_charge_cpu(
            q_e,
            inv_vol,
            e_r_step,
            e_z_step,
            b_r,
            b_z,
            config=cfg,
            ion_mass_kg=XENON_MASS_KG,
            alpha_prev=alpha_cpu,
        )
        alpha_warp = stage.d_alpha_node.numpy()
        assert np.max(np.abs(alpha_warp - alpha_cpu)) < 1.0e-12

    # 3. Summary stats over plasma nodes only
    summary = stage.summary_cpu()
    plasma_vals = alpha_cpu[plasma_flat != 0]
    assert summary["alpha_min"] == pytest.approx(float(np.min(plasma_vals)), rel=1e-12, abs=1e-15)
    assert summary["alpha_mean"] == pytest.approx(float(np.mean(plasma_vals)), rel=1e-12, abs=1e-15)
    assert summary["alpha_max"] == pytest.approx(float(np.max(plasma_vals)), rel=1e-12, abs=1e-15)
    assert summary["alpha_p95"] == pytest.approx(
        float(np.percentile(plasma_vals, 95.0)), rel=1e-12, abs=1e-15
    )

    # 4. Reset restores alpha_min everywhere
    stage.reset()
    wp.synchronize_device("cpu")
    np.testing.assert_allclose(stage.d_alpha_node.numpy(), cfg.alpha_min, rtol=0.0, atol=1e-15)


@pytest.mark.skipif(wp is None, reason="NVIDIA Warp not installed")
def test_warp_cpu_sample_local_alpha_bilinear() -> None:
    nr, nz = 5, 8
    dr = 0.5e-3
    dz = 1.0e-3
    z_min = -2.0e-3

    # Exact bilinear test field alpha(r, z) = 0.02 + 12.0 * r + 5.0 * (z - z_min) + 800.0 * r * (z - z_min)
    r_nodes = np.arange(nr + 1, dtype=np.float64) * dr
    z_nodes = z_min + np.arange(nz + 1, dtype=np.float64) * dz
    rr, zz = np.meshgrid(r_nodes, z_nodes, indexing="ij")
    alpha_2d = 0.02 + 12.0 * rr + 5.0 * (zz - z_min) + 800.0 * rr * (zz - z_min)
    alpha_flat = np.ascontiguousarray(alpha_2d.ravel(), dtype=np.float64)

    # Sample at interior points, exact corners, boundaries, and out-of-bounds clamped points
    rng = np.random.default_rng(99)
    n_interior = 64
    rp_int = rng.uniform(0.0, nr * dr, size=n_interior)
    zp_int = rng.uniform(z_min, z_min + nz * dz, size=n_interior)

    rp_special = np.array([
        0.0,
        nr * dr,
        0.0,
        nr * dr,
        -1.0e-3,          # clamped below r=0
        (nr + 2) * dr,    # clamped above r=nr*dr
        2.3 * dr,
        2.3 * dr,
    ])
    zp_special = np.array([
        z_min,
        z_min,
        z_min + nz * dz,
        z_min + nz * dz,
        z_min + 3.4 * dz,
        z_min + 3.4 * dz,
        z_min - 2.0e-3,            # clamped below z_min
        z_min + (nz + 3) * dz,     # clamped above z_max
    ])

    rp = np.concatenate([rp_int, rp_special])
    zp = np.concatenate([zp_int, zp_special])

    d_alpha = wp.array(alpha_flat, dtype=wp.float64, device="cpu")
    d_rp = wp.array(rp, dtype=wp.float64, device="cpu")
    d_zp = wp.array(zp, dtype=wp.float64, device="cpu")
    d_out = wp.zeros(rp.size, dtype=wp.float64, device="cpu")

    wp.launch(
        _test_sample_alpha_kernel,
        dim=rp.size,
        inputs=[d_alpha, nr, nz, dr, dz, z_min, d_rp, d_zp, d_out],
        device="cpu",
    )
    wp.synchronize_device("cpu")
    warp_vals = d_out.numpy()

    cpu_vals = sample_local_alpha_bilinear_cpu(alpha_flat, nr, nz, dr, dz, z_min, rp, zp)
    assert np.max(np.abs(warp_vals - cpu_vals)) < 1.0e-14

    # Exact reproduction of the bilinear polynomial on the clamped coordinates
    rp_clamped = np.clip(rp, 0.0, nr * dr)
    zp_clamped = np.clip(zp, z_min, z_min + nz * dz)
    exact_vals = (
        0.02
        + 12.0 * rp_clamped
        + 5.0 * (zp_clamped - z_min)
        + 800.0 * rp_clamped * (zp_clamped - z_min)
    )
    assert np.max(np.abs(warp_vals - exact_vals)) < 1.0e-14
