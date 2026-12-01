"""T3.5 tests: GPU Cut-Cell Analytic Particle Wall Intersection, Oblique Yamamura Sputtering & Sub-Cell SEE.

Verifies:
1. Exact analytic ray-cone hit coordinates (r_hit, z_hit) and unit inward normal (n_r, n_z)
   to < 1e-13 on straight, converging (4.0 -> 3.0 mm), and diverging (3.0 -> 4.5 mm) Brandt 2016
   cones on both CPU and CUDA.
2. Exact incidence angle theta_inc, Yamamura sputter yield comparison between true tilted cone
   normal vs staircased radial normal, and exact 1/cos(alpha_wall) tilted surface-area sputtering
   accumulation.
3. Sub-cell SEE Lambertian emission strictly satisfying v_see . n_inward > 0 and plasma-side
   birth placement for 100% of emitted secondaries on tilted cones, plus exact oblique Vaughan
   SEE yield parity.
4. CUDA graph capture compatibility and exact CPU vs CUDA parity (< 1e-12).
"""

from __future__ import annotations

from math import atan, cos, degrees, hypot, pi, radians, sin, sqrt

import numpy as np
import pytest

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

pytestmark = pytest.mark.skipif(wp is None, reason="NVIDIA Warp is unavailable")

from cft_revival.pic2d.cut_cell import (
    WALL_MAT_AL2O3,
    WALL_MAT_BN,
    WALL_MAT_CONDUCTOR,
    build_piecewise_wall_profile,
)
from cft_revival.pic2d.cut_cell_wall_gpu import (
    SEE_COMP_NONE,
    CutCellWallGPU,
    specular_reflect_inward_wp,
    yamamura_sputter_yield_single_wp,
)
from cft_revival.pic2d.models import (
    ELECTRON_MASS_KG,
    EV_J,
    XENON_MASS_KG,
    ChannelGeometry,
)
from cft_revival.pic2d.see import (
    MATERIALS as SEE_MATERIALS,
)
from cft_revival.pic2d.see import (
    SEEConfig,
    low_energy_elastic_yield,
    vaughan_yield,
)
from cft_revival.pic2d.sputtering import (
    SputterConfig,
    relativistic_kinetic_energy_ev,
    sputter_params_array,
    sputter_yield_m3_per_ion,
)

if wp is not None:

    @wp.kernel
    def _check_funcs_kernel(
        params: wp.array(dtype=wp.float64),
        out_y: wp.array(dtype=wp.float64),
        out_vr: wp.array(dtype=wp.float64),
        out_vz: wp.array(dtype=wp.float64),
    ):
        nr = wp.float64(-0.9922778767136677)
        nz = wp.float64(0.12403473458920847)
        vr_i = wp.float64(1.0e4)
        vz_i = wp.float64(1.7320508075688772e4)
        out_y[0] = yamamura_sputter_yield_single_wp(
            vr_i, wp.float64(0.0), vz_i, nr, nz, wp.float64(XENON_MASS_KG), params
        )
        v_ref = specular_reflect_inward_wp(vr_i, vz_i, nr, nz)
        out_vr[0] = v_ref[0]
        out_vz[0] = v_ref[1]


def _devices() -> list[str]:
    if wp is None:
        return []
    wp.init()
    devs = ["cpu"]
    if wp.is_cuda_available():
        devs.append("cuda:0")
    return devs


DEVICES = _devices()


def _brandt_straight() -> ChannelGeometry:
    """Straight 3.0 mm bore channel."""
    return ChannelGeometry(
        bore_radius_m=3.0e-3,
        z_min_m=0.0,
        z_max_m=24.0e-3,
        cone_start_z_m=24.0e-3,
        exit_radius_m=3.0e-3,
    )


def _brandt_converging() -> ChannelGeometry:
    """Brandt 2016 converging cone: 4.0 mm bore -> 3.0 mm exit over 12 mm cone."""
    return ChannelGeometry(
        bore_radius_m=4.0e-3,
        z_min_m=0.0,
        z_max_m=24.0e-3,
        cone_start_z_m=12.0e-3,
        exit_radius_m=3.0e-3,
    )


def _brandt_diverging() -> ChannelGeometry:
    """Brandt 2016 diverging cone: 3.0 mm bore -> 4.5 mm exit over 12 mm cone."""
    return ChannelGeometry(
        bore_radius_m=3.0e-3,
        z_min_m=0.0,
        z_max_m=24.0e-3,
        cone_start_z_m=12.0e-3,
        exit_radius_m=4.5e-3,
    )


def _speed_from_ev(energy_ev: float, mass_kg: float) -> float:
    return sqrt(2.0 * energy_ev * EV_J / mass_kg)


# ---------------------------------------------------------------------------
# Test 1: Exact analytic ray-cone hit coordinates & unit inward normals (< 1e-13)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_1_exact_analytic_ray_cone_intersection_straight_converging_diverging(device: str) -> None:
    """Verify (r_hit, z_hit) and unit inward normal (n_r, n_z) to < 1e-13 on CPU & CUDA."""

    # --- A. Straight bore (3.0 -> 3.0 mm, Al2O3) ---
    geom_str = _brandt_straight()
    wall_str = CutCellWallGPU(geom_str, device=device, wall_material="Al2O3", capacity=16)

    r0 = np.array([2.4e-3, 2.0e-3, 2.8e-3, 2.5e-3], dtype=np.float64)
    z0 = np.array([6.0e-3, 10.0e-3, 18.0e-3, 5.0e-3], dtype=np.float64)
    r1 = np.array([3.6e-3, 4.0e-3, 2.8e-3, 1.0e-3], dtype=np.float64)
    z1 = np.array([6.0e-3, 14.0e-3, 22.0e-3, 8.0e-3], dtype=np.float64)
    vr = np.array([1.0e4, 1.0e4, 0.0, -5.0e3], dtype=np.float64)
    vt = np.zeros(4, dtype=np.float64)
    vz = np.array([0.0, 2.0e4, 1.0e4, 5.0e3], dtype=np.float64)

    res = wall_str.process_batch(r0, z0, r1, z1, vr, vt, vz, run_see=False)
    assert np.array_equal(res.hit, np.array([1, 1, 0, 0], dtype=np.int32))
    assert np.array_equal(res.seg_idx, np.array([0, 0, -1, -1], dtype=np.int32))
    assert np.array_equal(res.mat_id, np.array([WALL_MAT_AL2O3, WALL_MAT_AL2O3, -1, -1], dtype=np.int32))

    # Ray 0: radial crossing t=0.5, r=3.0 mm, z=6.0 mm, inward normal (-1, 0)
    assert abs(res.t_hit[0] - 0.5) < 1e-13
    assert abs(res.r_hit[0] - 3.0e-3) < 1e-13
    assert abs(res.z_hit[0] - 6.0e-3) < 1e-13
    assert abs(res.n_r[0] - (-1.0)) < 1e-13
    assert abs(res.n_z[0] - 0.0) < 1e-13

    # Ray 1: diagonal crossing r=2->4 mm over z=10->14 mm -> t=0.5, r=3 mm, z=12 mm
    assert abs(res.t_hit[1] - 0.5) < 1e-13
    assert abs(res.r_hit[1] - 3.0e-3) < 1e-13
    assert abs(res.z_hit[1] - 12.0e-3) < 1e-13
    assert abs(res.n_r[1] - (-1.0)) < 1e-13
    assert abs(res.n_z[1] - 0.0) < 1e-13

    # --- B. Converging Brandt 2016 cone (4.0 -> 3.0 mm over z in [12, 24] mm) ---
    geom_conv = _brandt_converging()
    dr_c = 3.0e-3 - 4.0e-3
    dz_c = 24.0e-3 - 12.0e-3
    len_c = hypot(dr_c, dz_c)
    # Unit inward normal into plasma: (-dz/L, +dr/L) -> both negative!
    nr_conv_exp = -dz_c / len_c
    nz_conv_exp = dr_c / len_c
    assert nr_conv_exp < 0.0 and nz_conv_exp < 0.0

    wall_conv = CutCellWallGPU(
        geom_conv,
        device=device,
        wall_material="Al2O3",
        cone_material="BN",
        capacity=16,
    )
    # Ray 0: straight bore hit at z=6 mm (r: 3.5 -> 4.5 mm => t=0.5, r=4.0 mm)
    # Ray 1: purely axial +z flight at r=3.5 mm from z=10 mm -> z=22 mm hits cone midpoint z=18 mm (t=8/12=2/3)
    # Ray 2: radial hit on cone at z=18 mm (R=3.5 mm): r=3.0 -> 4.0 mm => t=0.5, r=3.5 mm, z=18 mm
    # Ray 3: oblique hit on cone from (r=2.5, z=14) to (r=4.5, z=22):
    #        R(z) = 4.0 - (1/12)*(z - 12); r(t) = 2.5 + 2t, z(t) = 14 + 8t
    #        2.5 + 2t = 4.0 - (1/12)*(2 + 8t) => (2 + 8/12)t = 1.5 - 2/12 => (8/3)t = 4/3 => t = 0.5!
    #        r_hit = 3.5 mm, z_hit = 18.0 mm
    # Ray 4: parallel to converging cone strictly inside plasma -> miss
    r0_c = np.array([3.5e-3, 3.5e-3, 3.0e-3, 2.5e-3, 3.0e-3], dtype=np.float64)
    z0_c = np.array([6.0e-3, 10.0e-3, 18.0e-3, 14.0e-3, 12.0e-3], dtype=np.float64)
    r1_c = np.array([4.5e-3, 3.5e-3, 4.0e-3, 4.5e-3, 2.0e-3], dtype=np.float64)
    z1_c = np.array([6.0e-3, 22.0e-3, 18.0e-3, 22.0e-3, 24.0e-3], dtype=np.float64)
    v_zeros = np.zeros(5, dtype=np.float64)
    res_c = wall_conv.process_batch(
        r0_c, z0_c, r1_c, z1_c, r1_c - r0_c, v_zeros, z1_c - z0_c, run_see=False
    )

    assert np.array_equal(res_c.hit, np.array([1, 1, 1, 1, 0], dtype=np.int32))
    assert np.array_equal(res_c.seg_idx, np.array([0, 1, 1, 1, -1], dtype=np.int32))
    assert np.array_equal(
        res_c.mat_id,
        np.array([WALL_MAT_AL2O3, WALL_MAT_BN, WALL_MAT_BN, WALL_MAT_BN, -1], dtype=np.int32),
    )

    t_exp_c = np.array([0.5, 2.0 / 3.0, 0.5, 0.5], dtype=np.float64)
    r_exp_c = np.array([4.0e-3, 3.5e-3, 3.5e-3, 3.5e-3], dtype=np.float64)
    z_exp_c = np.array([6.0e-3, 18.0e-3, 18.0e-3, 18.0e-3], dtype=np.float64)
    nr_exp_c = np.array([-1.0, nr_conv_exp, nr_conv_exp, nr_conv_exp], dtype=np.float64)
    nz_exp_c = np.array([0.0, nz_conv_exp, nz_conv_exp, nz_conv_exp], dtype=np.float64)

    assert np.max(np.abs(res_c.t_hit[:4] - t_exp_c)) < 1e-13
    assert np.max(np.abs(res_c.r_hit[:4] - r_exp_c)) < 1e-13
    assert np.max(np.abs(res_c.z_hit[:4] - z_exp_c)) < 1e-13
    assert np.max(np.abs(res_c.n_r[:4] - nr_exp_c)) < 1e-13
    assert np.max(np.abs(res_c.n_z[:4] - nz_exp_c)) < 1e-13
    assert np.max(np.abs(res_c.n_r[:4] ** 2 + res_c.n_z[:4] ** 2 - 1.0)) < 1e-14

    # --- C. Diverging Brandt 2016 cone (3.0 -> 4.5 mm over z in [12, 24] mm) ---
    geom_div = _brandt_diverging()
    dr_d = 4.5e-3 - 3.0e-3
    dz_d = 24.0e-3 - 12.0e-3
    len_d = hypot(dr_d, dz_d)
    # Unit inward normal into plasma: (-dz/L, +dr/L) -> n_r < 0, n_z > 0!
    nr_div_exp = -dz_d / len_d
    nz_div_exp = dr_d / len_d
    assert nr_div_exp < 0.0 and nz_div_exp > 0.0

    wall_div = CutCellWallGPU(geom_div, device=device, wall_material="Al2O3", capacity=16)
    # Ray 0: radial hit on cone at z=18 mm (R=3.75 mm): r=3.25 -> 4.25 mm => t=0.5
    # Ray 1: upstream axial -z hit on diverging cone at r=3.75 mm from z=22 -> 14 mm => hits z=18 mm (t=0.5)
    # Ray 2: exact vertex hit at bore-cone junction (r=3.0 mm, z=12.0 mm) from (2.5, 11.5) -> (3.5, 12.5) => t=0.5
    # Ray 3: parallel to diverging cone inside plasma -> miss
    # Ray 4: starting on wall moving strictly inward into plasma -> miss (never re-traps SEE!)
    r0_d = np.array([3.25e-3, 3.75e-3, 2.5e-3, 2.5e-3, 3.75e-3], dtype=np.float64)
    z0_d = np.array([18.0e-3, 22.0e-3, 11.5e-3, 12.0e-3, 18.0e-3], dtype=np.float64)
    r1_d = np.array([4.25e-3, 3.75e-3, 3.5e-3, 4.0e-3, 3.75e-3 + 0.5e-3 * nr_div_exp], dtype=np.float64)
    z1_d = np.array([18.0e-3, 14.0e-3, 12.5e-3, 24.0e-3, 18.0e-3 + 0.5e-3 * nz_div_exp], dtype=np.float64)
    res_d = wall_div.process_batch(
        r0_d, z0_d, r1_d, z1_d, r1_d - r0_d, v_zeros, z1_d - z0_d, run_see=False
    )

    assert np.array_equal(res_d.hit, np.array([1, 1, 1, 0, 0], dtype=np.int32))
    assert np.max(np.abs(res_d.t_hit[:3] - 0.5)) < 1e-13
    assert np.max(np.abs(res_d.r_hit[:3] - np.array([3.75e-3, 3.75e-3, 3.0e-3]))) < 1e-13
    assert np.max(np.abs(res_d.z_hit[:3] - np.array([18.0e-3, 18.0e-3, 12.0e-3]))) < 1e-13
    # Cone hits have exact tilted inward normal
    assert np.max(np.abs(res_d.n_r[:2] - nr_div_exp)) < 1e-13
    assert np.max(np.abs(res_d.n_z[:2] - nz_div_exp)) < 1e-13
    assert np.max(np.abs(res_d.n_r[:3] ** 2 + res_d.n_z[:3] ** 2 - 1.0)) < 1e-14
    # Exact wall equation r_hit == R_wall(z_hit) holds to < 1e-15 (ZERO staircasing!)
    assert np.max(np.abs(res_d.r_hit[:3] - geom_div.wall_radius_m(res_d.z_hit[:3]))) < 1e-15


# ---------------------------------------------------------------------------
# Test 2: Exact incidence angle, Yamamura yield vs staircased normal & 1/cos(alpha) area
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("material", ["Al2O3", "BN"])
def test_2_incidence_angle_yamamura_sputtering_and_tilted_surface_area(
    device: str,
    material: str,
) -> None:
    """Verify exact tilted incidence angle, Yamamura yield error eliminated vs staircasing, and dA = 2*pi*r_mid*L."""

    geom_div = _brandt_diverging()  # 3.0 -> 4.5 mm over 12 mm => alpha = atan(1.5/12) = 7.125 deg
    alpha_rad = atan(1.5 / 12.0)
    assert degrees(alpha_rad) == pytest.approx(7.1250163489, rel=1e-6)

    sput_cfg = SputterConfig(enabled=True, material=material, wall_thickness_m=1.0e-3)
    wall = CutCellWallGPU(
        geom_div,
        device=device,
        wall_material=material,
        sputter_config=sput_cfg,
        axial_bins=24,
        capacity=32,
    )

    # Ion impact energy = 300 eV Xe+ across a range of flight angles phi measured from +r toward +z
    # (phi = 0 => purely radial; phi = 60 deg => oblique downstream ion hitting diverging cone at
    # theta_true = phi + alpha = 67.125 deg right at the Yamamura peak, whereas staircased radial
    # normal sees only 60.0 deg!). Also include azimuthal swirl v_t != 0 on the final particle.
    e_ion_ev = 300.0
    v_mag = _speed_from_ev(e_ion_ev, XENON_MASS_KG)
    phi_deg = np.array([0.0, 30.0, 50.0, 60.0, 65.0, 72.0], dtype=np.float64)
    n_p = phi_deg.size + 1

    vr = np.empty(n_p, dtype=np.float64)
    vt = np.zeros(n_p, dtype=np.float64)
    vz = np.empty(n_p, dtype=np.float64)
    for idx, deg in enumerate(phi_deg):
        vr[idx] = v_mag * cos(radians(deg))
        vz[idx] = v_mag * sin(radians(deg))
    # Final ion: 30 deg swirl + radial/axial components
    vr[-1] = v_mag * cos(radians(30.0)) * cos(radians(45.0))
    vt[-1] = v_mag * sin(radians(30.0))
    vz[-1] = v_mag * cos(radians(30.0)) * sin(radians(45.0))

    # All ions cross the diverging cone at z = 18 mm (R_wall = 3.75 mm)
    r0 = np.full(n_p, 3.25e-3, dtype=np.float64)
    z0 = np.full(n_p, 18.0e-3, dtype=np.float64)
    r1 = np.full(n_p, 4.25e-3, dtype=np.float64)
    z1 = np.full(n_p, 18.0e-3, dtype=np.float64)

    base_w = 1.0e8
    wall.reset_accumulators()
    res = wall.process_batch(
        r0,
        z0,
        r1,
        z1,
        vr,
        vt,
        vz,
        sputter_mass_kg=XENON_MASS_KG,
        base_weight=base_w,
        accumulate_sputter=True,
        run_see=False,
    )

    assert np.all(res.hit == 1)
    assert np.all(res.seg_idx == 1)

    # Exact tilted incidence angle verification (< 1e-13)
    nr_exp = -cos(alpha_rad)
    nz_exp = sin(alpha_rad)
    speed = np.sqrt(vr**2 + vt**2 + vz**2)
    cos_expected = np.abs(vr * nr_exp + vz * nz_exp) / speed
    theta_expected = np.arccos(np.clip(cos_expected, 0.0, 1.0))

    assert np.max(np.abs(res.cos_inc - cos_expected)) < 1e-13
    assert np.max(np.abs(res.theta_inc_rad - theta_expected)) < 1e-13

    # Exact parity with CPU reference Yamamura yield from sputtering.py (< 1e-12)
    e_rel_ev = relativistic_kinetic_energy_ev(vr, vt, vz, XENON_MASS_KG)
    y_true_ref = sputter_yield_m3_per_ion(e_rel_ev, cos_expected, material)
    assert isinstance(y_true_ref, np.ndarray)
    np.testing.assert_allclose(res.sputter_yield_m3, y_true_ref, rtol=1e-12, atol=0.0)

    # Quantitative comparison vs staircased radial normal (-1, 0):
    # At phi = 60 deg, true cone incidence is 67.125 deg (Yamamura peak!) vs staircased 60.0 deg;
    # at phi = 72 deg, true cone incidence is 79.125 deg (past peak, dropping rapidly) vs staircased 72.0 deg!
    cos_stair = np.abs(vr) / speed
    y_stair = sputter_yield_m3_per_ion(e_rel_ev, cos_stair, material)
    assert isinstance(y_stair, np.ndarray)

    # phi = 60 deg (index 3): true tilted yield significantly exceeds staircased yield (> 6% difference)
    rel_diff_60 = abs(res.sputter_yield_m3[3] - y_stair[3]) / res.sputter_yield_m3[3]
    assert res.sputter_yield_m3[3] > y_stair[3]
    assert rel_diff_60 > 0.05

    # phi = 72 deg (index 5): true tilted incidence is 79.125 deg vs 72.0 deg -> huge > 25% staircasing overprediction!
    rel_diff_72 = abs(res.sputter_yield_m3[5] - y_stair[5]) / res.sputter_yield_m3[5]
    assert y_stair[5] > res.sputter_yield_m3[5]
    assert rel_diff_72 > 0.25

    # Also verify converging cone (4.0 -> 3.0 mm, alpha = -4.76 deg) flips the sign of incidence shift
    geom_conv = _brandt_converging()
    wall_conv = CutCellWallGPU(
        geom_conv,
        device=device,
        wall_material=material,
        sputter_config=sput_cfg,
        axial_bins=24,
        capacity=8,
    )
    # Ion at phi = 55 deg (+r, +z) hitting converging cone has true incidence 55 - 4.76 = 50.24 deg
    # (smaller than staircased 55 deg -> lower Yamamura yield by > 8%!).
    v_conv_r = np.array([v_mag * cos(radians(55.0))], dtype=np.float64)
    v_conv_t = np.array([0.0], dtype=np.float64)
    v_conv_z = np.array([v_mag * sin(radians(55.0))], dtype=np.float64)
    res_conv = wall_conv.process_batch(
        np.array([3.0e-3]),
        np.array([18.0e-3]),
        np.array([4.0e-3]),
        np.array([18.0e-3]),
        v_conv_r,
        v_conv_t,
        v_conv_z,
        sputter_mass_kg=XENON_MASS_KG,
        accumulate_sputter=False,
        run_see=False,
    )
    alpha_conv = atan(-1.0 / 12.0)  # -4.7636 deg
    assert res_conv.theta_inc_rad[0] == pytest.approx(radians(55.0) + alpha_conv, abs=1e-13)
    y_conv_stair = float(
        sputter_yield_m3_per_ion(
            float(relativistic_kinetic_energy_ev(v_conv_r[0], 0.0, v_conv_z[0], XENON_MASS_KG)),
            cos(radians(55.0)),
            material,
        )
    )
    assert res_conv.sputter_yield_m3[0] < y_conv_stair
    assert abs(res_conv.sputter_yield_m3[0] - y_conv_stair) / y_conv_stair > 0.08

    # Exact tilted surface-area weighting verification: dA = 2 * pi * r_mid * sqrt(dr^2 + dz^2)
    elapsed_s = 10.0
    summary = wall.sputter_summary_cpu(elapsed_time_s=elapsed_s)
    expected_cone_area = 2.0 * pi * (0.5 * (3.0e-3 + 4.5e-3)) * hypot(1.5e-3, 12.0e-3)
    stair_cone_area = 2.0 * pi * (0.5 * (3.0e-3 + 4.5e-3)) * 12.0e-3
    assert summary["seg_area_m2"][1] == pytest.approx(expected_cone_area, rel=1e-13)
    assert summary["seg_area_tilt_factor"][1] == pytest.approx(1.0 / cos(alpha_rad), rel=1e-13)
    assert expected_cone_area > stair_cone_area

    total_vol_exp = float(base_w * np.sum(y_true_ref))
    assert summary["seg_eroded_vol_m3"][1] == pytest.approx(total_vol_exp, rel=1e-12)
    assert summary["seg_eroded_depth_m"][1] == pytest.approx(
        total_vol_exp / expected_cone_area, rel=1e-12
    )
    # All impacts land at z = 18.0 mm (bin 18 out of 24 over [0, 24] mm; dz = 1 mm)
    bin_idx = 18
    r_bin_lo = float(geom_div.wall_radius_m(18.0e-3))
    r_bin_hi = float(geom_div.wall_radius_m(19.0e-3))
    expected_bin_area = 2.0 * pi * (0.5 * (r_bin_lo + r_bin_hi)) * hypot(r_bin_hi - r_bin_lo, 1.0e-3)
    assert summary["bin_area_m2"][bin_idx] == pytest.approx(expected_bin_area, rel=1e-13)
    assert summary["bin_eroded_vol_m3"][bin_idx] == pytest.approx(total_vol_exp, rel=1e-12)
    assert summary["bin_eroded_depth_m"][bin_idx] == pytest.approx(
        total_vol_exp / expected_bin_area, rel=1e-12
    )


# ---------------------------------------------------------------------------
# Test 3: Sub-cell SEE Lambertian emission strictly satisfies v_see . n_inward > 0
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cone_kind", ["diverging", "converging"])
def test_3_subcell_see_lambertian_emission_strictly_inward(
    device: str,
    cone_kind: str,
) -> None:
    """100% of emitted SEE electrons satisfy v_see . n_inward > 0 and are born inside the plasma."""

    geom = _brandt_diverging() if cone_kind == "diverging" else _brandt_converging()
    see_cfg = SEEConfig(
        enabled=True,
        material="Al2O3",
        yield_model="vaughan_components",
        emission_temperature_ev=2.0,
    )
    n_p = 4096
    wall = CutCellWallGPU(
        geom,
        device=device,
        wall_material="Al2O3",
        see_config=see_cfg,
        capacity=n_p,
    )

    rng = np.random.default_rng(2026)
    z_hit_target = rng.uniform(12.2e-3, 23.8e-3, size=n_p)
    r_wall_at_z = geom.wall_radius_m(z_hit_target)
    # Start 0.3 mm inside plasma, finish 0.3 mm past wall along radial ray
    r0 = r_wall_at_z - 0.3e-3
    r1 = r_wall_at_z + 0.3e-3
    z0 = z_hit_target.copy()
    z1 = z_hit_target.copy()

    # Primary electron energies from 15 to 400 eV (covers low-energy elastic bump, true secondaries,
    # elastic reflection, and inelastic backscattering!)
    e_prim_ev = rng.uniform(15.0, 400.0, size=n_p)
    v_prim = np.sqrt(2.0 * e_prim_ev * EV_J / ELECTRON_MASS_KG)
    ang = rng.uniform(-0.4 * pi, 0.4 * pi, size=n_p)
    vr = v_prim * np.cos(ang)
    vt = v_prim * rng.uniform(-0.2, 0.2, size=n_p)
    vz = v_prim * np.sin(ang)

    # Force 1 emitted secondary per impact so all 4096 tilted-wall impacts emit and are tested!
    res = wall.process_batch(
        r0,
        z0,
        r1,
        z1,
        vr,
        vt,
        vz,
        see_primary_mass_kg=ELECTRON_MASS_KG,
        accumulate_sputter=False,
        run_see=True,
        force_see_emit=True,
        seed=777,
    )

    assert np.all(res.hit == 1)
    assert np.all(res.see_count == 1)
    assert np.all(res.see_component != SEE_COMP_NONE)

    # 1) STRICT inward velocity check: v_see . n_inward > 0 for 100% of emitted electrons!
    v_dot_n = res.see_vr * res.n_r + res.see_vz * res.n_z
    assert np.all(np.isfinite(v_dot_n))
    assert np.all(v_dot_n > 0.0), f"min(v_see . n_inward) = {np.min(v_dot_n)}"

    # 2) STRICT sub-cell plasma-side birth placement: never tunnels into the dielectric!
    r_wall_birth = geom.wall_radius_m(res.see_z)
    assert np.all(res.see_r < r_wall_birth), "Emitted SEE electron tunneled into dielectric!"
    # Distance from exact analytic hit point equals nudge_m
    birth_disp = np.hypot(res.see_r - res.r_hit, res.see_z - res.z_hit)
    np.testing.assert_allclose(birth_disp, wall.nudge_m, rtol=1e-6, atol=1e-16)

    # 3) Lambertian cosine distribution check: <cos(theta_emit)> == 2/3 for cosine law
    v_see_mag = np.sqrt(res.see_vr**2 + res.see_vt**2 + res.see_vz**2)
    cos_emit = v_dot_n / v_see_mag
    assert np.all((cos_emit > 0.0) & (cos_emit <= 1.0 + 1e-14))
    mean_cos = float(np.mean(cos_emit))
    assert abs(mean_cos - (2.0 / 3.0)) < 0.02, f"Expected Lambertian <cos> ~ 0.667, got {mean_cos:.4f}"

    # 4) Exact oblique Vaughan + Sydorenko SEE yield parity vs CPU reference (see.py)
    mat_see = SEE_MATERIALS["Al2O3"]
    # Exact relativistic kinetic energy matches warp_backend.kinetic_energy
    c_light = 299792458.0
    v2 = vr**2 + vt**2 + vz**2
    gm1 = (v2 / (c_light * c_light)) / (1.0 + np.sqrt(1.0 - v2 / (c_light * c_light)))
    ke_ev = gm1 * ELECTRON_MASS_KG * (c_light * c_light) / EV_J
    delta_ref = vaughan_yield(
        ke_ev,
        res.theta_inc_rad,
        delta_max=mat_see.delta_max,
        energy_max_ev=mat_see.energy_max_ev,
        energy_threshold_ev=mat_see.energy_threshold_ev,
        smoothness=mat_see.smoothness,
        k_rise=mat_see.k_rise,
        k_fall=mat_see.k_fall,
    ) + low_energy_elastic_yield(
        ke_ev,
        peak=mat_see.low_energy_elastic_peak,
        peak_ev=mat_see.low_energy_elastic_peak_ev,
        threshold_ev=mat_see.low_energy_elastic_threshold_ev,
        decay_ev=mat_see.low_energy_elastic_decay_ev,
    )
    np.testing.assert_allclose(res.see_yield, delta_ref, rtol=1e-12, atol=1e-14)

    # 5) Conductor segment does NOT emit by default
    prof_cond = build_piecewise_wall_profile(
        [(3.0e-3, 0.0, 4.5e-3, 12.0e-3, WALL_MAT_CONDUCTOR)],
        axial_bins=12,
    )
    wall_cond = CutCellWallGPU(prof_cond, device=device, see_config=see_cfg, capacity=8)
    rc = wall_cond.process_batch(
        np.array([3.25e-3]),
        np.array([6.0e-3]),
        np.array([4.25e-3]),
        np.array([6.0e-3]),
        np.array([5.0e6]),
        np.array([0.0]),
        np.array([0.0]),
        run_see=True,
        force_see_emit=True,
        emit_on_conductor=False,
    )
    assert rc.hit[0] == 1
    assert rc.mat_id[0] == WALL_MAT_CONDUCTOR
    assert rc.see_count[0] == 0
    assert rc.see_component[0] == SEE_COMP_NONE


# ---------------------------------------------------------------------------
# Test 4: CUDA graph capture compatibility & exact CPU vs CUDA parity (< 1e-12)
# ---------------------------------------------------------------------------


def test_4_cuda_graph_capture_and_cpu_cuda_parity() -> None:
    """Verify CUDA graph capture/replay and exact CPU vs CUDA parity (< 1e-12)."""

    wp.init()
    geom = _brandt_diverging()
    sput_cfg = SputterConfig(enabled=True, material="Al2O3", yield_multiplier=1.25)
    see_cfg = SEEConfig(enabled=True, material="Al2O3", emission_temperature_ev=2.0)

    n_p = 512
    rng = np.random.default_rng(42)
    z0 = rng.uniform(1.0e-3, 23.0e-3, size=n_p)
    r_w = geom.wall_radius_m(z0)
    # Mix of ~75% hits (bore + diverging cone) and ~25% misses
    hits_intended = rng.random(n_p) < 0.75
    r0 = r_w - rng.uniform(0.1e-3, 0.5e-3, size=n_p)
    r1 = np.where(hits_intended, r_w + rng.uniform(0.1e-3, 0.6e-3, size=n_p), r0 - 0.1e-3)
    z1 = np.clip(z0 + rng.uniform(-0.4e-3, 0.4e-3, size=n_p), 0.1e-3, 23.9e-3)

    e_ev = rng.uniform(60.0, 500.0, size=n_p)
    speed_i = np.sqrt(2.0 * e_ev * EV_J / XENON_MASS_KG)
    phi = rng.uniform(-0.4 * pi, 0.4 * pi, size=n_p)
    vr = speed_i * np.cos(phi)
    vt = speed_i * rng.uniform(-0.2, 0.2, size=n_p)
    vz = speed_i * np.sin(phi)
    w_mult = rng.uniform(0.5, 2.0, size=n_p)

    # 1) CPU reference run
    wall_cpu = CutCellWallGPU(
        geom,
        device="cpu",
        wall_material="Al2O3",
        cone_material="BN",
        sputter_config=sput_cfg,
        see_config=see_cfg,
        axial_bins=24,
        capacity=n_p,
    )
    wall_cpu.reset_accumulators()
    res_cpu = wall_cpu.process_batch(
        r0,
        z0,
        r1,
        z1,
        vr,
        vt,
        vz,
        sputter_mass_kg=XENON_MASS_KG,
        see_primary_mass_kg=ELECTRON_MASS_KG,
        base_weight=1.0e7,
        weight_mult=w_mult,
        accumulate_sputter=True,
        run_see=True,
        force_see_emit=True,
        seed=9001,
    )
    sum_cpu = wall_cpu.sputter_summary_cpu(elapsed_time_s=1.0)
    assert int(np.sum(res_cpu.hit)) > 200

    if not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable; CPU path verified")

    # 2) Direct CUDA run -> exact parity with CPU (< 1e-12)
    wall_cuda = CutCellWallGPU(
        geom,
        device="cuda:0",
        wall_material="Al2O3",
        cone_material="BN",
        sputter_config=sput_cfg,
        see_config=see_cfg,
        axial_bins=24,
        capacity=n_p,
    )
    wall_cuda.reset_accumulators()
    res_cuda = wall_cuda.process_batch(
        r0,
        z0,
        r1,
        z1,
        vr,
        vt,
        vz,
        sputter_mass_kg=XENON_MASS_KG,
        see_primary_mass_kg=ELECTRON_MASS_KG,
        base_weight=1.0e7,
        weight_mult=w_mult,
        accumulate_sputter=True,
        run_see=True,
        force_see_emit=True,
        seed=9001,
    )
    sum_cuda = wall_cuda.sputter_summary_cpu(elapsed_time_s=1.0)

    assert np.array_equal(res_cuda.hit, res_cpu.hit)
    assert np.array_equal(res_cuda.seg_idx, res_cpu.seg_idx)
    assert np.array_equal(res_cuda.mat_id, res_cpu.mat_id)
    assert np.array_equal(res_cuda.see_count, res_cpu.see_count)
    assert np.array_equal(res_cuda.see_component, res_cpu.see_component)

    np.testing.assert_allclose(res_cuda.t_hit, res_cpu.t_hit, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(res_cuda.r_hit, res_cpu.r_hit, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(res_cuda.z_hit, res_cpu.z_hit, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(res_cuda.n_r, res_cpu.n_r, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(res_cuda.n_z, res_cpu.n_z, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(res_cuda.theta_inc_rad, res_cpu.theta_inc_rad, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(res_cuda.cos_inc, res_cpu.cos_inc, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(res_cuda.sputter_yield_m3, res_cpu.sputter_yield_m3, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(res_cuda.see_yield, res_cpu.see_yield, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(res_cuda.see_r, res_cpu.see_r, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(res_cuda.see_z, res_cpu.see_z, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(res_cuda.see_vr, res_cpu.see_vr, rtol=1e-12, atol=1e-8)
    np.testing.assert_allclose(res_cuda.see_vt, res_cpu.see_vt, rtol=1e-12, atol=1e-8)
    np.testing.assert_allclose(res_cuda.see_vz, res_cpu.see_vz, rtol=1e-12, atol=1e-8)

    np.testing.assert_allclose(
        sum_cuda["seg_eroded_vol_m3"], sum_cpu["seg_eroded_vol_m3"], rtol=1e-12, atol=0.0
    )
    np.testing.assert_allclose(
        sum_cuda["seg_eroded_depth_m"], sum_cpu["seg_eroded_depth_m"], rtol=1e-12, atol=0.0
    )
    np.testing.assert_allclose(
        sum_cuda["bin_eroded_vol_m3"], sum_cpu["bin_eroded_vol_m3"], rtol=1e-12, atol=0.0
    )
    np.testing.assert_allclose(
        sum_cuda["bin_eroded_depth_m"], sum_cpu["bin_eroded_depth_m"], rtol=1e-12, atol=0.0
    )

    # 3) CUDA Graph capture & replay test (zero allocation, zero host sync inside capture)
    d_r0 = wp.array(r0, dtype=wp.float64, device="cuda:0")
    d_z0 = wp.array(z0, dtype=wp.float64, device="cuda:0")
    d_r1 = wp.array(r1, dtype=wp.float64, device="cuda:0")
    d_z1 = wp.array(z1, dtype=wp.float64, device="cuda:0")
    d_vr = wp.array(vr, dtype=wp.float64, device="cuda:0")
    d_vt = wp.array(vt, dtype=wp.float64, device="cuda:0")
    d_vz = wp.array(vz, dtype=wp.float64, device="cuda:0")
    d_w = wp.array(w_mult, dtype=wp.float64, device="cuda:0")

    wall_cuda.set_seed(9001)
    # Warmup launch before graph capture (standard CUDA graph requirement)
    wall_cuda.reset_accumulators()
    wall_cuda.launch_step(
        d_r0,
        d_z0,
        d_r1,
        d_z1,
        d_vr,
        d_vt,
        d_vz,
        n_p,
        sputter_mass_kg=XENON_MASS_KG,
        see_primary_mass_kg=ELECTRON_MASS_KG,
        base_weight=1.0e7,
        weight_mult=d_w,
        accumulate_sputter=True,
        run_see=True,
        force_see_emit=True,
    )
    wp.synchronize_device("cuda:0")

    # Capture graph containing launch_step (accumulates on every replay)
    with wp.ScopedCapture(device="cuda:0") as capture:
        wall_cuda.launch_step(
            d_r0,
            d_z0,
            d_r1,
            d_z1,
            d_vr,
            d_vt,
            d_vz,
            n_p,
            sputter_mass_kg=XENON_MASS_KG,
            see_primary_mass_kg=ELECTRON_MASS_KG,
            base_weight=1.0e7,
            weight_mult=d_w,
            accumulate_sputter=True,
            run_see=True,
            force_see_emit=True,
        )

    # Reset accumulators, replay captured graph 3 times, verify 3x exact accumulation & exact outputs!
    wall_cuda.reset_accumulators()
    for _ in range(3):
        wp.capture_launch(capture.graph)
    wp.synchronize_device("cuda:0")

    res_graph = wall_cuda.readback_batch(n_p)
    sum_graph = wall_cuda.sputter_summary_cpu(elapsed_time_s=1.0)

    assert np.array_equal(res_graph.hit, res_cpu.hit)
    np.testing.assert_allclose(res_graph.r_hit, res_cpu.r_hit, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(res_graph.z_hit, res_cpu.z_hit, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(res_graph.sputter_yield_m3, res_cpu.sputter_yield_m3, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(res_graph.see_vr, res_cpu.see_vr, rtol=1e-12, atol=1e-8)
    np.testing.assert_allclose(res_graph.see_vz, res_cpu.see_vz, rtol=1e-12, atol=1e-8)
    np.testing.assert_allclose(
        sum_graph["seg_eroded_vol_m3"], 3.0 * sum_cpu["seg_eroded_vol_m3"], rtol=1e-12, atol=0.0
    )
    np.testing.assert_allclose(
        sum_graph["bin_eroded_depth_m"], 3.0 * sum_cpu["bin_eroded_depth_m"], rtol=1e-12, atol=0.0
    )


# ---------------------------------------------------------------------------
# Test 5: Plume front face (dielectric + conductor split) & reusable wp.func checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_5_plume_front_face_and_specular_reflection_wp_func(device: str) -> None:
    """Verify plume front-face dielectric/conductor split and specular_reflect_inward_wp."""

    geom_plume = ChannelGeometry(
        bore_radius_m=3.0e-3,
        z_min_m=0.0,
        z_max_m=12.0e-3,
        cone_start_z_m=6.0e-3,
        exit_radius_m=4.0e-3,
        plume_radius_m=6.0e-3,
        plume_length_m=6.0e-3,
        body_dielectric_radius_m=5.0e-3,
    )
    wall = CutCellWallGPU(
        geom_plume,
        device=device,
        wall_material="Al2O3",
        see_config=SEEConfig(enabled=True, material="Al2O3"),
        capacity=8,
    )
    # Ray 0 hits dielectric front face (r=4.5 mm, z=12 mm) moving upstream (-z): inward normal (0, +1), mat=Al2O3
    # Ray 1 hits conductor front face (r=5.5 mm, z=12 mm) moving upstream (-z): inward normal (0, +1), mat=CONDUCTOR
    r0 = np.array([4.5e-3, 5.5e-3], dtype=np.float64)
    z0 = np.array([13.0e-3, 13.0e-3], dtype=np.float64)
    r1 = np.array([4.5e-3, 5.5e-3], dtype=np.float64)
    z1 = np.array([11.0e-3, 11.0e-3], dtype=np.float64)
    v_e = _speed_from_ev(100.0, ELECTRON_MASS_KG)
    res = wall.process_batch(
        r0,
        z0,
        r1,
        z1,
        np.zeros(2, dtype=np.float64),
        np.zeros(2, dtype=np.float64),
        np.array([-v_e, -v_e], dtype=np.float64),
        run_see=True,
        force_see_emit=True,
        seed=101,
    )
    assert np.array_equal(res.hit, np.array([1, 1], dtype=np.int32))
    assert np.array_equal(res.mat_id, np.array([WALL_MAT_AL2O3, WALL_MAT_CONDUCTOR], dtype=np.int32))
    assert np.max(np.abs(res.n_r - 0.0)) < 1e-14
    assert np.max(np.abs(res.n_z - 1.0)) < 1e-14
    # Dielectric front face emits into plume (+z), conductor front face emits 0
    assert res.see_count[0] == 1 and res.see_vz[0] > 0.0 and res.see_z[0] > 12.0e-3
    assert res.see_count[1] == 0

    # Verify reusable single-material @wp.func and specular reflection @wp.func directly
    d_params = sputter_params_array(SputterConfig(enabled=True, material="Al2O3"), device=device)
    d_y = wp.zeros(1, dtype=wp.float64, device=device)
    d_vr = wp.zeros(1, dtype=wp.float64, device=device)
    d_vz = wp.zeros(1, dtype=wp.float64, device=device)
    wp.launch(_check_funcs_kernel, dim=1, inputs=[d_params, d_y, d_vr, d_vz], device=device)
    wp.synchronize_device(device)

    nr_v = -0.9922778767136677
    nz_v = 0.12403473458920847
    vr_v, vz_v = 1.0e4, 1.7320508075688772e4
    e_v = relativistic_kinetic_energy_ev(vr_v, 0.0, vz_v, XENON_MASS_KG)
    cos_v = abs(vr_v * nr_v + vz_v * nz_v) / hypot(vr_v, vz_v)
    assert float(d_y.numpy()[0]) == pytest.approx(
        float(sputter_yield_m3_per_ion(e_v, cos_v, "Al2O3")), rel=1e-12
    )
    vr_out = float(d_vr.numpy()[0])
    vz_out = float(d_vz.numpy()[0])
    assert hypot(vr_out, vz_out) == pytest.approx(hypot(vr_v, vz_v), rel=1e-14)
    assert (vr_out * nr_v + vz_out * nz_v) == pytest.approx(-(vr_v * nr_v + vz_v * nz_v), rel=1e-14)

