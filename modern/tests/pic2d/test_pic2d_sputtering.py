"""CPU-only unit and Warp-CPU parity tests for Section B2 ceramic sputtering model."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cft_revival.pic2d.models import (
    ELEMENTARY_CHARGE_C,
    EV_J,
    XENON_MASS_KG,
    PIC2DValidationError,
)
from cft_revival.pic2d.sputtering import (
    COS_THETA_MIN,
    MM3_PER_C_TO_M3_PER_ION,
    SPUTTER_MATERIALS,
    SputterConfig,
    SputterMaterial,
    erosion_profile_and_lifetime,
    relativistic_kinetic_energy_ev,
    resolve_sputter_material,
    sputter_params_array,
    sputter_yield_m3_per_ion,
    sputter_yield_mm3_per_c,
    yamamura_angular_factor,
)

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]


if wp is not None:
    from cft_revival.pic2d.sputtering import (
        WarpSputterStage,
        sputter_volume_m3_wp,
    )

    @wp.kernel
    def _eval_sputter_volume_grid_kernel(
        energies: wp.array(dtype=wp.float64),
        cos_thetas: wp.array(dtype=wp.float64),
        params: wp.array(dtype=wp.float64),
        out_vol: wp.array(dtype=wp.float64),
    ):
        idx = wp.tid()
        out_vol[idx] = sputter_volume_m3_wp(energies[idx], cos_thetas[idx], params)


# -- material calibration and angular physics -----------------------------------------------------


def test_builtin_materials_and_case_insensitive_lookup():
    assert set(SPUTTER_MATERIALS) == {"BN", "Al2O3"}
    bn = resolve_sputter_material("bn")
    al = resolve_sputter_material("AL2O3")
    assert bn is SPUTTER_MATERIALS["BN"]
    assert al is SPUTTER_MATERIALS["Al2O3"]
    assert resolve_sputter_material(bn) is bn
    assert bn.density_kg_m3 == pytest.approx(2100.0)
    assert bn.threshold_ev == pytest.approx(35.0)
    assert al.density_kg_m3 == pytest.approx(3950.0)
    assert al.threshold_ev == pytest.approx(45.0)
    with pytest.raises(PIC2DValidationError):
        resolve_sputter_material("SiC")


def test_threshold_strictly_zero_at_and_below_threshold():
    for energy in (-10.0, 0.0, 10.0, 34.9, 35.0):
        assert sputter_yield_m3_per_ion(energy, 1.0, "BN") == 0.0
        assert sputter_yield_mm3_per_c(energy, 1.0, "BN") == 0.0
    for energy in (-10.0, 0.0, 10.0, 35.0, 44.99, 45.0):
        assert sputter_yield_m3_per_ion(energy, 1.0, "Al2O3") == 0.0
        assert sputter_yield_mm3_per_c(energy, 1.0, "Al2O3") == 0.0

    # Vectorized check across thresholds
    energies = np.array([0.0, 10.0, 34.9, 35.0, 45.0], dtype=np.float64)
    assert np.all(sputter_yield_m3_per_ion(energies, 1.0, "Al2O3") == 0.0)
    bn_vals = sputter_yield_m3_per_ion(energies, 1.0, "BN")
    assert np.all(bn_vals[:4] == 0.0)
    assert bn_vals[4] > 0.0


def test_calibrated_normal_incidence_yields_and_monotonicity():
    y_bn_300 = sputter_yield_mm3_per_c(300.0, 1.0, "BN")
    y_al_300 = sputter_yield_mm3_per_c(300.0, 1.0, "Al2O3")
    assert 0.035 <= y_bn_300 <= 0.055
    assert 0.015 <= y_al_300 <= 0.026
    assert y_bn_300 > y_al_300

    # Exact unit conversion check: 1 mm^3/C = 1e-9 * e m^3/ion
    assert sputter_yield_m3_per_ion(300.0, 1.0, "BN") == pytest.approx(
        y_bn_300 * MM3_PER_C_TO_M3_PER_ION, rel=1e-14
    )
    assert MM3_PER_C_TO_M3_PER_ION == pytest.approx(1.0e-9 * ELEMENTARY_CHARGE_C, rel=1e-15)

    # 500 eV literature targets
    y_bn_500 = sputter_yield_mm3_per_c(500.0, 1.0, "BN")
    y_al_500 = sputter_yield_mm3_per_c(500.0, 1.0, "Al2O3")
    assert 0.08 <= y_bn_500 <= 0.11
    assert 0.04 <= y_al_500 <= 0.06

    # Monotonic increase from threshold up to 500 eV
    for mat_name in ("BN", "Al2O3"):
        mat = SPUTTER_MATERIALS[mat_name]
        energies = np.linspace(mat.threshold_ev + 1.0, 500.0, 200)
        yields = sputter_yield_m3_per_ion(energies, 1.0, mat)
        assert isinstance(yields, np.ndarray)
        assert np.all(np.isfinite(yields))
        assert np.all(np.diff(yields) > 0.0)

    # Sensitivity yield_multiplier scaling
    assert sputter_yield_m3_per_ion(300.0, 1.0, "BN", yield_multiplier=2.5) == pytest.approx(
        2.5 * sputter_yield_m3_per_ion(300.0, 1.0, "BN"), rel=1e-14
    )
    assert sputter_yield_m3_per_ion(300.0, 1.0, "BN", yield_multiplier=0.0) == 0.0


def test_yamamura_angular_dependence_peak_and_grazing_cutoff():
    angles_deg = np.linspace(0.0, 90.0, 901)
    cos_angles = np.cos(np.radians(angles_deg))

    for mat_name in ("BN", "Al2O3"):
        f_vals = yamamura_angular_factor(cos_angles, mat_name)
        assert isinstance(f_vals, np.ndarray)
        assert np.all(np.isfinite(f_vals))
        assert f_vals[0] == 1.0
        assert yamamura_angular_factor(1.0, mat_name) == 1.0
        assert yamamura_angular_factor(1.0 + 1e-12, mat_name) == 1.0

        peak_idx = int(np.argmax(f_vals))
        peak_deg = float(angles_deg[peak_idx])
        peak_val = float(f_vals[peak_idx])
        assert 55.0 <= peak_deg <= 75.0
        assert peak_val > 1.5
        assert 2.0 <= peak_val <= 2.8

        # Grazing incidence strictly 0.0 at >= 89.5 deg and 90 deg
        assert yamamura_angular_factor(COS_THETA_MIN, mat_name) == 0.0
        assert yamamura_angular_factor(0.0, mat_name) == 0.0
        assert yamamura_angular_factor(-0.1, mat_name) == 0.0
        assert f_vals[-1] == 0.0
        assert sputter_yield_m3_per_ion(300.0, 0.0, mat_name) == 0.0


# -- SputterConfig validation & serialization -----------------------------------------------------


def test_sputter_config_validation_and_roundtrip():
    default_cfg = SputterConfig()
    assert default_cfg.enabled is False
    assert default_cfg.material == "Al2O3"
    assert default_cfg.wall_thickness_m == pytest.approx(1.0e-3)
    assert default_cfg.yield_multiplier == pytest.approx(1.0)
    assert default_cfg.include_front_face is False

    cfg = SputterConfig(
        enabled=True,
        material="BN",
        wall_thickness_m=1.5e-3,
        yield_multiplier=1.25,
        include_front_face=True,
    )
    d = cfg.to_dict()
    assert d["material"] == "BN"
    assert d["constants"]["threshold_ev"] == 35.0
    assert SputterConfig.from_dict(d) == cfg

    with pytest.raises(PIC2DValidationError):
        SputterConfig(material="unknown")
    with pytest.raises(PIC2DValidationError):
        SputterConfig(wall_thickness_m=0.0)
    with pytest.raises(PIC2DValidationError):
        SputterConfig(yield_multiplier=-0.1)
    with pytest.raises(PIC2DValidationError):
        SputterConfig(enabled=1)  # type: ignore[arg-type]
    with pytest.raises(PIC2DValidationError):
        SputterMaterial(
            name="bad",
            density_kg_m3=2000.0,
            threshold_ev=30.0,
            yield_scale_m3_per_ion=1e-29,
            e_ref_ev=300.0,
            p_e=1.0,
            e_peak_ev=4000.0,
            q_e=1.0,
            f_angle=2.0,
            sigma_angle=0.0,
        )


# -- erosion_profile_and_lifetime -----------------------------------------------------------------


def test_erosion_profile_and_lifetime_scalar_and_variable_radius():
    r_wall = 2.0e-3
    dz = 1.0e-3
    elapsed_s = 10.0
    thickness_m = 1.0e-3
    area_col = 2.0 * math.pi * r_wall * dz

    # Target erosion rates: [0, 1 nm/s, 4 nm/s, 2 nm/s] -> known eroded volumes
    target_rates_m_s = np.array([0.0, 1.0e-9, 4.0e-9, 2.0e-9], dtype=np.float64)
    eroded_vol = target_rates_m_s * area_col * elapsed_s

    res = erosion_profile_and_lifetime(eroded_vol, r_wall, dz, elapsed_s, thickness_m)
    assert res["peak_col"] == 2
    assert res["peak_erosion_m_s"] == pytest.approx(4.0e-9, rel=1e-14)
    assert res["peak_erosion_nm_s"] == pytest.approx(4.0, rel=1e-14)
    # 1 nm/s = 3.6 mm/khr -> 4 nm/s = 14.4 mm/khr
    assert res["peak_erosion_mm_khr"] == pytest.approx(14.4, rel=1e-14)
    assert res["mean_erosion_nm_s"] == pytest.approx(1.75, rel=1e-14)
    assert res["total_eroded_vol_m3"] == pytest.approx(float(np.sum(eroded_vol)), rel=1e-14)
    # 1 mm at 4 nm/s = 250,000 s = 69.4444... hr
    expected_life_hr = (thickness_m / 4.0e-9) / 3600.0
    assert res["lifetime_hr"] == pytest.approx(expected_life_hr, rel=1e-14)
    np.testing.assert_allclose(res["erosion_nm_s_per_col"], [0.0, 1.0, 4.0, 2.0], rtol=1e-14)

    # Variable-radius (diverging nozzle): same volume at 2 mm vs 4 mm radius gives 2x erosion rate
    radii = np.array([2.0e-3, 2.0e-3, 4.0e-3, 4.0e-3], dtype=np.float64)
    uniform_vol = np.full(4, 1.0e-9 * area_col * elapsed_s, dtype=np.float64)
    res_div = erosion_profile_and_lifetime(uniform_vol, radii, dz, elapsed_s, thickness_m)
    np.testing.assert_allclose(res_div["erosion_nm_s_per_col"], [1.0, 1.0, 0.5, 0.5], rtol=1e-14)
    assert res_div["peak_col"] == 0
    assert res_div["lifetime_hr"] == pytest.approx((thickness_m / 1.0e-9) / 3600.0, rel=1e-14)

    # Zero erosion -> infinite lifetime (both elapsed > 0 and elapsed == 0)
    res_zero = erosion_profile_and_lifetime(np.zeros(4), r_wall, dz, elapsed_s, thickness_m)
    assert res_zero["peak_erosion_nm_s"] == 0.0
    assert math.isinf(res_zero["lifetime_hr"])
    res_t0 = erosion_profile_and_lifetime(np.zeros(4), r_wall, dz, 0.0, thickness_m)
    assert res_t0["peak_erosion_nm_s"] == 0.0
    assert math.isinf(res_t0["lifetime_hr"])

    # Invalid inputs fail closed
    with pytest.raises(PIC2DValidationError):
        erosion_profile_and_lifetime(eroded_vol, r_wall, dz, 0.0, thickness_m)
    with pytest.raises(PIC2DValidationError):
        erosion_profile_and_lifetime(eroded_vol, np.array([2.0e-3, 3.0e-3]), dz, elapsed_s, thickness_m)


# -- Warp CPU vs NumPy parity tests (strictly device="cpu") ---------------------------------------


@pytest.mark.skipif(wp is None, reason="NVIDIA Warp is unavailable")
@pytest.mark.parametrize("material", ["BN", "Al2O3"])
@pytest.mark.parametrize("yield_multiplier", [1.0, 1.75])
def test_warp_cpu_sputter_volume_func_parity(material: str, yield_multiplier: float):
    cfg = SputterConfig(enabled=True, material=material, yield_multiplier=yield_multiplier)
    d_params = sputter_params_array(cfg, device="cpu")

    e_grid = np.array([0.0, 20.0, 35.0, 45.0, 45.5, 80.0, 150.0, 300.0, 500.0, 1200.0, 3000.0])
    ang_deg = np.array([0.0, 15.0, 35.0, 55.0, 67.0, 75.0, 85.0, 89.4, 89.5, 90.0])
    ee, cc = np.meshgrid(e_grid, np.cos(np.radians(ang_deg)), indexing="ij")
    e_flat = ee.ravel()
    c_flat = cc.ravel()

    d_e = wp.array(e_flat, dtype=wp.float64, device="cpu")
    d_c = wp.array(c_flat, dtype=wp.float64, device="cpu")
    d_out = wp.zeros(e_flat.size, dtype=wp.float64, device="cpu")

    wp.launch(
        _eval_sputter_volume_grid_kernel,
        dim=e_flat.size,
        inputs=[d_e, d_c, d_params, d_out],
        device="cpu",
    )
    wp.synchronize_device("cpu")
    got = d_out.numpy()
    expected = sputter_yield_m3_per_ion(e_flat, c_flat, material, yield_multiplier=yield_multiplier)
    assert isinstance(expected, np.ndarray)

    zero_mask = expected == 0.0
    assert np.all(got[zero_mask] == 0.0)
    pos_mask = ~zero_mask
    np.testing.assert_allclose(got[pos_mask], expected[pos_mask], rtol=1e-12, atol=0.0)


def _speed_from_ev(energy_ev: float, mass_kg: float = XENON_MASS_KG) -> float:
    return math.sqrt(2.0 * energy_ev * EV_J / mass_kg)


@pytest.mark.skipif(wp is None, reason="NVIDIA Warp is unavailable")
def test_warp_cpu_sputter_wall_impacts_kernel_parity_and_flags():
    """End-to-end Warp CPU vs NumPy parity for sputter_wall_impacts_kernel & WarpSputterStage.

    Covers:
    - Multiple ion velocities, angles (0 deg, 60 deg, grazing 89.8 deg), and sub-threshold ions;
    - Variable macro-particle weight multipliers (weight_mult);
    - Multiply-charged Xe2+ ion gaining 2x radial electric acceleration in the sheath;
    - Unflagged slot (wall_hit=0) ignored;
    - Front-face conductor exclusion (r_new >= body_dielectric_radius_m);
    - Front-face dielectric toggle (include_front_face=False vs True);
    - clear_flag=0 (preserve wall_hit for SEE) vs clear_flag=1 (clear all flagged wall_hit slots);
    - reset(), enabled=False no-op, and summary_cpu() parity.
    """
    nr, nz = 10, 12
    dr = 0.5e-3
    dz = 1.0e-3
    z_min = 0.0
    dt = 2.0e-9
    base_weight = 1.0e6
    body_dielectric_radius_m = 4.0e-3  # r = 8 * dr; conductor for r >= 4.0 mm

    # L-shaped plasma domain:
    # - Channel (j < 6): plasma for i < 4 (wall at r = 2.0 mm = 4 * dr)
    # - Plume   (j >= 6): plasma for all i < nr (front face at z = 6.0 mm for i >= 4)
    plasma_cell_2d = np.zeros((nr, nz), dtype=np.int32)
    plasma_cell_2d[:4, :6] = 1
    plasma_cell_2d[:, 6:] = 1
    plasma_cell = plasma_cell_2d.ravel()

    # Uniform radial electric field E_r = 2.5e5 V/m inside channel so Xe2+ gets 2x dv_r vs Xe+
    e_r_val = 2.5e5
    n_nodes = (nr + 1) * (nz + 1)
    e_r_arr = np.full(n_nodes, e_r_val, dtype=np.float64)
    e_z_arr = np.zeros(n_nodes, dtype=np.float64)
    b_r_arr = np.zeros(n_nodes, dtype=np.float64)
    b_z_arr = np.zeros(n_nodes, dtype=np.float64)

    # Construct 9 test ion slots (pre-push positions inside plasma cells):
    # 0: Radial wall hit at col j=1, ~300 eV normal incidence, Xe+, w=1.0
    # 1: Radial wall hit at col j=2, ~300 eV at ~60 deg obliquity (cos_theta ~ 0.5), Xe+, w=2.5
    # 2: Radial wall hit at col j=2, Xe2+ (charge_state=2) in E_r field, w=1.5
    # 3: Radial wall hit at col j=3, sub-threshold (~15 eV), Xe+, w=3.0 (0 vol, counts impact)
    # 4: Radial wall hit at col j=4, grazing (~89.8 deg), Xe+, w=1.0 (0 vol, counts impact)
    # 5: Unflagged slot (wall_hit=0) at col j=1, ~400 eV -> MUST be ignored
    # 6: Front-face dielectric hit (NORMAL_PLUS_Z at z=6.0 mm, r=3.0 mm < 4.0 mm), ~300 eV, w=2.0
    # 7: Front-face conductor hit (NORMAL_PLUS_Z at z=6.0 mm, r=4.5 mm >= 4.0 mm), ~300 eV -> EXCLUDED
    # 8: Out-of-slots sentinel (p=8 >= slots[1]=8) with wall_hit=1 -> MUST be ignored
    v300 = _speed_from_ev(300.0)
    v15 = _speed_from_ev(15.0)
    v400 = _speed_from_ev(400.0)

    r_init = np.array(
        [
            1.99e-3,  # 0: crosses r = 2.0 mm (i=3 -> i=4)
            1.99e-3,  # 1: crosses r = 2.0 mm
            1.99e-3,  # 2: crosses r = 2.0 mm, Xe2+
            1.99e-3,  # 3: crosses r = 2.0 mm, low energy
            1.9999e-3,  # 4: crosses r = 2.0 mm at grazing angle
            1.99e-3,  # 5: wall_hit = 0
            3.0e-3,  # 6: plume (i=6, j=6), crosses z = 6.0 mm backward -> NORMAL_PLUS_Z (dielectric)
            4.5e-3,  # 7: plume (i=9, j=6), crosses z = 6.0 mm backward -> NORMAL_PLUS_Z (conductor)
            1.99e-3,  # 8: beyond slots[1]
        ],
        dtype=np.float64,
    )
    z_init = np.array(
        [
            1.5e-3,  # col 1
            2.5e-3,  # col 2
            2.5e-3,  # col 2
            3.5e-3,  # col 3
            4.5e-3,  # col 4
            1.5e-3,  # col 1 (ignored)
            6.01e-3,  # just outside front face (j=6), moves -z into j=5 (solid)
            6.01e-3,  # conductor front face
            1.5e-3,  # beyond slots[1]
        ],
        dtype=np.float64,
    )
    # Grazing velocity: cos(89.8 deg) = 0.00349, so v_r ~ 75 m/s, v_z ~ 21000 m/s
    # Note E_r accelerates v_r by q*E_r*dt/m ~ 367 m/s, so set pre-push v_r0 = -300 m/s so post-push v_r ~ +67 m/s!
    dv_r_xe1 = ELEMENTARY_CHARGE_C * e_r_val * dt / XENON_MASS_KG
    vr_init = np.array(
        [
            v300,  # 0: normal
            0.5 * v300 - dv_r_xe1,  # 1: post-push vr = 0.5 * v300 -> oblique
            0.8 * v300,  # 2: Xe2+ gets +2*dv_r_xe1
            v15 - dv_r_xe1,  # 3: post-push ~15 eV (sub-threshold)
            70.0 - dv_r_xe1,  # 4: post-push vr = 70 m/s, vz = v300 -> cos_theta ~ 0.0033 < COS_THETA_MIN
            v400,  # 5: unflagged
            -dv_r_xe1,  # 6: post-push vr = 0, hits front face normally along -z
            -dv_r_xe1,  # 7: post-push vr = 0, hits conductor front face along -z
            v400,  # 8: beyond slots[1]
        ],
        dtype=np.float64,
    )
    vt_init = np.array(
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        dtype=np.float64,
    )
    vz_init = np.array(
        [
            0.0,
            math.sqrt(3.0) * 0.5 * v300,  # 1: speed = v300, cos_theta = 0.5 (60 deg)
            0.0,
            0.0,
            v300,  # 4: grazing angle (~89.81 deg)
            0.0,
            -v300,  # 6: hits front face along -z
            -v300,  # 7: hits conductor front face along -z
            0.0,
        ],
        dtype=np.float64,
    )
    wall_hit_init = np.array([1, 1, 1, 1, 1, 0, 1, 1, 1], dtype=np.int32)
    charge_state_init = np.array([1, 1, 2, 1, 1, 1, 1, 1, 1], dtype=np.int32)
    weight_mult_init = np.array([1.0, 2.5, 1.5, 3.0, 1.0, 2.0, 2.0, 2.0, 5.0], dtype=np.float64)
    slots_init = np.array([0, 8], dtype=np.int32)  # ion slot = 1 has 8 active slots (indices 0..7)

    # Exact CPU reference calculation (B=0, uniform E_r => exact relativistic Boris dv_r = q*E_r*dt/m for v<<c;
    # compute exact relativistic Boris push in NumPy so parity holds to < 1e-12!)
    def _cpu_expected(material: str, include_front_face: bool) -> tuple[np.ndarray, np.ndarray]:
        exp_vol = np.zeros(nz, dtype=np.float64)
        exp_imp = np.zeros(nz, dtype=np.float64)
        c2 = 299792458.0**2
        for idx in range(8):
            if wall_hit_init[idx] == 0:
                continue
            q_eff = ELEMENTARY_CHARGE_C * max(int(charge_state_init[idx]), 1)
            vx0, vy0, vz0 = vr_init[idx], vt_init[idx], vz_init[idx]
            sp2 = vx0 * vx0 + vy0 * vy0 + vz0 * vz0
            gamma0 = 1.0 / math.sqrt(1.0 - sp2 / c2)
            # B = 0 relativistic Boris: u_new = u_0 + (q_eff * dt / m) * E
            ux = gamma0 * vx0 + (q_eff * dt / XENON_MASS_KG) * e_r_val
            uy = gamma0 * vy0
            uz = gamma0 * vz0
            gamma_n = math.sqrt(1.0 + (ux * ux + uy * uy + uz * uz) / c2)
            vx, vy, vz = ux / gamma_n, uy / gamma_n, uz / gamma_n
            x_new = r_init[idx] + vx * dt
            y_new = vy * dt
            r_new = math.hypot(x_new, y_new)
            cos_a = x_new / r_new if r_new > 0.0 else 1.0
            sin_a = y_new / r_new if r_new > 0.0 else 0.0
            vr_n = vx * cos_a + vy * sin_a
            vt_n = -vx * sin_a + vy * cos_a
            vz_n = vz
            z_new = z_init[idx] + vz_n * dt
            if r_new >= body_dielectric_radius_m:
                continue
            is_front = idx in (6, 7)
            if is_front and not include_front_face:
                continue
            speed = math.sqrt(vr_n * vr_n + vt_n * vt_n + vz_n * vz_n)
            v_norm = vz_n if is_front else vr_n
            cos_th = min(1.0, abs(v_norm) / speed) if speed > 0.0 else 1.0
            e_ev = relativistic_kinetic_energy_ev(vr_n, vt_n, vz_n, XENON_MASS_KG)
            vol_m3 = sputter_yield_m3_per_ion(e_ev, cos_th, material)
            col = int(np.clip(math.floor((z_new - z_min) / dz), 0, nz - 1))
            exp_vol[col] += base_weight * weight_mult_init[idx] * vol_m3
            exp_imp[col] += weight_mult_init[idx]
        return exp_vol, exp_imp

    # Upload static device arrays once (CPU device)
    d_r = wp.array(r_init, dtype=wp.float64, device="cpu")
    d_z = wp.array(z_init, dtype=wp.float64, device="cpu")
    d_vr = wp.array(vr_init, dtype=wp.float64, device="cpu")
    d_vt = wp.array(vt_init, dtype=wp.float64, device="cpu")
    d_vz = wp.array(vz_init, dtype=wp.float64, device="cpu")
    d_slots = wp.array(slots_init, dtype=wp.int32, device="cpu")
    d_er = wp.array(e_r_arr, dtype=wp.float64, device="cpu")
    d_ez = wp.array(e_z_arr, dtype=wp.float64, device="cpu")
    d_br = wp.array(b_r_arr, dtype=wp.float64, device="cpu")
    d_bz = wp.array(b_z_arr, dtype=wp.float64, device="cpu")
    d_plasma = wp.array(plasma_cell, dtype=wp.int32, device="cpu")
    d_q = wp.array(charge_state_init, dtype=wp.int32, device="cpu")
    d_w = wp.array(weight_mult_init, dtype=wp.float64, device="cpu")

    # 1) Radial wall only (include_front_face=False) with clear_flag=0 (preserve wall_hit)
    cfg_radial = SputterConfig(enabled=True, material="BN", include_front_face=False)
    stage_radial = WarpSputterStage(
        cfg_radial, nz=nz, device="cpu", body_dielectric_radius_m=body_dielectric_radius_m
    )
    d_hit = wp.array(wall_hit_init.copy(), dtype=wp.int32, device="cpu")
    stage_radial.launch(
        r=d_r,
        z=d_z,
        vr=d_vr,
        vt=d_vt,
        vz=d_vz,
        wall_hit=d_hit,
        slots=d_slots,
        slot=1,
        dim=9,
        e_r=d_er,
        e_z=d_ez,
        b_r=d_br,
        b_z=d_bz,
        dr=dr,
        dz=dz,
        z_min=z_min,
        nr=nr,
        plasma_cell=d_plasma,
        charge=ELEMENTARY_CHARGE_C,
        ion_mass=XENON_MASS_KG,
        base_weight=base_weight,
        dt=dt,
        charge_state=d_q,
        weight_mult=d_w,
        weighted=True,
        clear_flag=0,
    )
    wp.synchronize_device("cpu")

    # clear_flag=0 MUST leave wall_hit untouched
    np.testing.assert_array_equal(d_hit.numpy(), wall_hit_init)

    exp_vol_rad, exp_imp_rad = _cpu_expected("BN", include_front_face=False)
    got_vol_rad = stage_radial.d_eroded_vol_col.numpy()
    got_imp_rad = stage_radial.d_sputter_impacts_col.numpy()
    np.testing.assert_allclose(got_vol_rad, exp_vol_rad, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(got_imp_rad, exp_imp_rad, rtol=1e-12, atol=0.0)
    # Verify sub-threshold (col 3) & grazing (col 4) had 0 eroded vol but counted impacts
    assert got_vol_rad[3] == 0.0 and got_imp_rad[3] == pytest.approx(3.0)
    assert got_vol_rad[4] == 0.0 and got_imp_rad[4] == pytest.approx(1.0)
    # Verify front-face dielectric (col 5) was NOT counted when include_front_face=False
    assert got_vol_rad[5] == 0.0 and got_imp_rad[5] == 0.0

    # Verify summary_cpu parity against erosion_profile_and_lifetime
    summary_rad = stage_radial.summary_cpu(wall_radius_m=2.0e-3, dz_m=dz, elapsed_time_s=1.0e-3)
    ref_rad = erosion_profile_and_lifetime(exp_vol_rad, 2.0e-3, dz, 1.0e-3, cfg_radial.wall_thickness_m)
    assert summary_rad["material"] == "BN"
    assert summary_rad["peak_col"] == ref_rad["peak_col"]
    assert summary_rad["peak_erosion_nm_s"] == pytest.approx(ref_rad["peak_erosion_nm_s"], rel=1e-12)
    assert summary_rad["lifetime_hr"] == pytest.approx(ref_rad["lifetime_hr"], rel=1e-12)
    assert summary_rad["total_sputter_impacts"] == pytest.approx(float(np.sum(exp_imp_rad)), rel=1e-12)

    # Verify reset() zeroes accumulators
    stage_radial.reset()
    wp.synchronize_device("cpu")
    assert np.all(stage_radial.d_eroded_vol_col.numpy() == 0.0)
    assert np.all(stage_radial.d_sputter_impacts_col.numpy() == 0.0)

    # 2) Include front-face dielectric (include_front_face=True) with clear_flag=1
    cfg_front = SputterConfig(enabled=True, material="Al2O3", include_front_face=True)
    stage_front = WarpSputterStage(
        cfg_front, nz=nz, device="cpu", body_dielectric_radius_m=body_dielectric_radius_m
    )
    d_hit_clear = wp.array(wall_hit_init.copy(), dtype=wp.int32, device="cpu")
    stage_front.launch(
        r=d_r,
        z=d_z,
        vr=d_vr,
        vt=d_vt,
        vz=d_vz,
        wall_hit=d_hit_clear,
        slots=d_slots,
        slot=1,
        dim=9,
        e_r=d_er,
        e_z=d_ez,
        b_r=d_br,
        b_z=d_bz,
        dr=dr,
        dz=dz,
        z_min=z_min,
        nr=nr,
        plasma_cell=d_plasma,
        charge=ELEMENTARY_CHARGE_C,
        ion_mass=XENON_MASS_KG,
        base_weight=base_weight,
        dt=dt,
        charge_state=d_q,
        weight_mult=d_w,
        weighted=True,
        clear_flag=1,
    )
    wp.synchronize_device("cpu")

    # clear_flag=1 MUST clear all active slots 0..7 (including conductor slot 7), leaving sentinel slot 8 untouched
    expected_flags_after = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1], dtype=np.int32)
    np.testing.assert_array_equal(d_hit_clear.numpy(), expected_flags_after)

    exp_vol_front, exp_imp_front = _cpu_expected("Al2O3", include_front_face=True)
    got_vol_front = stage_front.d_eroded_vol_col.numpy()
    got_imp_front = stage_front.d_sputter_impacts_col.numpy()
    np.testing.assert_allclose(got_vol_front, exp_vol_front, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(got_imp_front, exp_imp_front, rtol=1e-12, atol=0.0)
    # Front-face dielectric slot 6 (w=2.0) counted in col 5; conductor slot 7 (r=4.5 mm >= 4.0 mm) excluded
    assert got_vol_front[5] > 0.0
    assert got_imp_front[5] == pytest.approx(2.0)

    # 3) Disabled stage is a clean no-op
    cfg_off = SputterConfig(enabled=False, material="BN")
    stage_off = WarpSputterStage(cfg_off, nz=nz, device="cpu")
    d_hit_off = wp.array(wall_hit_init.copy(), dtype=wp.int32, device="cpu")
    stage_off.launch(
        r=d_r,
        z=d_z,
        vr=d_vr,
        vt=d_vt,
        vz=d_vz,
        wall_hit=d_hit_off,
        slots=d_slots,
        slot=1,
        dim=9,
        e_r=d_er,
        e_z=d_ez,
        b_r=d_br,
        b_z=d_bz,
        dr=dr,
        dz=dz,
        z_min=z_min,
        nr=nr,
        plasma_cell=d_plasma,
        charge=ELEMENTARY_CHARGE_C,
        ion_mass=XENON_MASS_KG,
        base_weight=base_weight,
        dt=dt,
        clear_flag=1,
    )
    wp.synchronize_device("cpu")
    assert np.all(stage_off.d_eroded_vol_col.numpy() == 0.0)
    assert np.all(stage_off.d_sputter_impacts_col.numpy() == 0.0)
    np.testing.assert_array_equal(d_hit_off.numpy(), wall_hit_init)
