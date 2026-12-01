"""Unit and physics verification tests for the Tier 2.3 axisymmetric Darwin EM solver."""

from __future__ import annotations

import json
from math import pi

import numpy as np
import pytest

from cft_revival.pic2d.darwin_em import (
    MU_0_H_PER_M,
    DarwinEMConfig,
    DarwinEMSolver,
    DarwinFieldResult,
    ampere_b_theta_cpu,
    collisionless_plasma_conductivity,
    combine_total_magnetic_field,
    curl_a_theta_cpu,
    deposit_current_cpu,
    deposit_multispecies_current_cpu,
    divergence_b_rz_cpu,
    full_box_node_volumes,
    radial_shape_areas,
)
from cft_revival.pic2d.mesh import build_mesh_masks
from cft_revival.pic2d.models import (
    ChannelGeometry,
    Grid2D,
    PIC2DValidationError,
    ParticleArrays,
    electron_species,
    xenon_ion_species,
)


def _cylinder_grid(radius_m: float = 0.01, length_m: float = 0.04, nr: int = 40, nz: int = 40) -> Grid2D:
    geom = ChannelGeometry(
        bore_radius_m=radius_m,
        z_min_m=0.0,
        z_max_m=length_m,
        cone_start_z_m=length_m,
        exit_radius_m=radius_m,
    )
    return Grid2D(geom, radial_cells=nr, axial_cells=nz)


# ---------------------------------------------------------------------------
# 1. Config validation & JSON round-trip
# ---------------------------------------------------------------------------


def test_darwin_config_defaults_and_json_roundtrip() -> None:
    default_cfg = DarwinEMConfig()
    assert default_cfg.enabled is False
    assert default_cfg.include_self_b_theta is True
    assert default_cfg.include_self_b_rz is True
    assert default_cfg.include_inductive_e_theta is True
    assert default_cfg.damping_alpha == 1.0
    assert default_cfg.max_b_self_t == 0.5
    assert default_cfg.boundary_mode == "open"

    custom = DarwinEMConfig(
        enabled=True,
        include_self_b_theta=True,
        include_self_b_rz=True,
        include_inductive_e_theta=False,
        damping_alpha=0.35,
        max_b_self_t=0.15,
        boundary_mode="dirichlet",
    )
    payload = json.dumps(custom.to_dict())
    restored = DarwinEMConfig.from_dict(json.loads(payload))
    assert restored == custom

    # Minimal dict fills defaults cleanly
    assert DarwinEMConfig.from_dict({}) == default_cfg

    # Frozen dataclass rejects mutation
    with pytest.raises(AttributeError):
        custom.enabled = False  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"enabled": 1},
        {"include_self_b_theta": "yes"},
        {"include_self_b_rz": None},
        {"include_inductive_e_theta": 0},
        {"damping_alpha": 0.0},
        {"damping_alpha": -0.2},
        {"damping_alpha": 1.01},
        {"damping_alpha": float("nan")},
        {"damping_alpha": True},
        {"max_b_self_t": 0.0},
        {"max_b_self_t": -0.1},
        {"max_b_self_t": float("inf")},
        {"boundary_mode": "periodic"},
    ],
)
def test_darwin_config_validation_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(PIC2DValidationError):
        DarwinEMConfig(**kwargs)  # type: ignore[arg-type]


def test_darwin_config_from_dict_rejects_unknown_keys_and_non_mapping() -> None:
    with pytest.raises(PIC2DValidationError):
        DarwinEMConfig.from_dict({"unknown_key": 1})
    with pytest.raises(PIC2DValidationError):
        DarwinEMConfig.from_dict(["not", "a", "mapping"])  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Exact Ampère's law test: B_theta from J_z
# ---------------------------------------------------------------------------


def test_ampere_uniform_axial_current_exact_machine_precision() -> None:
    grid = _cylinder_grid(radius_m=0.01, length_m=0.02, nr=40, nz=20)
    r = grid.r_m
    j0 = 2.5e4  # A/m^2

    # Full-channel uniform current J_z = J0 -> B_theta(r) = mu_0 * J0 * r / 2
    j_z = np.full(grid.node_shape, j0, dtype=np.float64)
    b_theta = ampere_b_theta_cpu(grid, j_z)
    expected = 0.5 * MU_0_H_PER_M * j0 * r[:, None] * np.ones((1, grid.axial_cells + 1))

    assert np.all(b_theta[0, :] == 0.0)
    max_rel_err = float(np.max(np.abs(b_theta[1:, :] - expected[1:, :])) / np.max(np.abs(expected)))
    assert max_rel_err < 1.0e-12

    # Finite-radius beam J_z = J0 for r <= R_beam: exact inside r <= R_beam
    i_beam = 20
    j_z_beam = np.zeros(grid.node_shape, dtype=np.float64)
    j_z_beam[: i_beam + 1, :] = j0
    b_theta_beam = ampere_b_theta_cpu(grid, j_z_beam)
    inside_err = float(
        np.max(np.abs(b_theta_beam[: i_beam + 1, :] - expected[: i_beam + 1, :]))
        / np.max(np.abs(expected[: i_beam + 1, :]))
    )
    assert inside_err < 1.0e-12


def test_ampere_linear_radial_profile_exact_and_magnetic_energy() -> None:
    radius = 0.01
    length = 0.02
    grid = _cylinder_grid(radius_m=radius, length_m=length, nr=80, nz=16)
    r = grid.r_m
    j0 = 1.0e5

    # J_z(r) = J0 * (1 - r / R) -> integral_0^r J_z r' dr' = J0 * (r^2 / 2 - r^3 / (3 R))
    j_z_lin = j0 * (1.0 - r[:, None] / radius) * np.ones((1, grid.axial_cells + 1))
    b_theta_lin = ampere_b_theta_cpu(grid, j_z_lin)
    expected_lin = MU_0_H_PER_M * j0 * (0.5 * r[:, None] - (r[:, None] ** 2) / (3.0 * radius))
    rel_err = float(np.max(np.abs(b_theta_lin - expected_lin)) / np.max(np.abs(expected_lin)))
    assert rel_err < 1.0e-12

    # Magnetic energy of uniform axial wire U_B = mu_0 * I^2 * L / (16 * pi)
    j_z_unif = np.full(grid.node_shape, j0, dtype=np.float64)
    total_current = j0 * pi * radius**2
    expected_energy = MU_0_H_PER_M * total_current**2 * length / (16.0 * pi)
    solver = DarwinEMSolver(grid, DarwinEMConfig(enabled=True, include_self_b_rz=False))
    res = solver.solve(None, None, j_z_unif)
    assert abs(res.magnetic_energy_j - expected_energy) / expected_energy < 1.0e-3


# ---------------------------------------------------------------------------
# 3. Exact infinite solenoid, Biot-Savart loop & div(B_self) == 0
# ---------------------------------------------------------------------------


def test_infinite_solenoid_current_sheet_exact() -> None:
    grid = _cylinder_grid(radius_m=0.02, length_m=0.04, nr=40, nz=24)
    k_sheet = 200.0  # A/m surface current density
    i_sheet = 20  # R_s = 0.01 m

    j_theta = np.zeros(grid.node_shape, dtype=np.float64)
    j_theta[i_sheet, :] = k_sheet / grid.dr_m

    solver = DarwinEMSolver(grid, DarwinEMConfig(enabled=True, boundary_mode="open"))
    res = solver.solve(None, j_theta, None)

    b_solenoid = MU_0_H_PER_M * k_sheet
    # Exact B_z = mu_0 * K strictly inside the solenoid (including r = 0 via L'Hopital limit!)
    inside_bz = res.b_z_self[:i_sheet, :]
    outside_bz = res.b_z_self[i_sheet + 1 :, :]
    assert float(np.max(np.abs(inside_bz - b_solenoid)) / b_solenoid) < 1.0e-12
    assert float(np.max(np.abs(outside_bz)) / b_solenoid) < 1.0e-12
    assert float(np.max(np.abs(res.b_r_self)) / b_solenoid) < 1.0e-12

    # Exact A_theta = (1/2) * mu_0 * K * r inside and (1/2) * mu_0 * K * R_s^2 / r outside
    r = grid.r_m
    r_s = r[i_sheet]
    expected_a = np.where(
        r[:, None] <= r_s,
        0.5 * b_solenoid * r[:, None],
        0.5 * b_solenoid * (r_s**2) / np.where(r[:, None] > 0.0, r[:, None], 1.0),
    )
    assert float(np.max(np.abs(res.a_theta - expected_a)) / np.max(expected_a)) < 1.0e-12

    # Discrete divergence vanishes identically everywhere
    div_b = divergence_b_rz_cpu(grid, res.b_r_self, res.b_z_self)
    scale = b_solenoid / min(grid.dr_m, grid.dz_m)
    assert float(np.max(np.abs(div_b))) < 1.0e-12 * scale


def test_biot_savart_circular_current_loop_benchmark() -> None:
    # Single circular current loop of radius r_0 at the centre of a large box
    r_max = 0.06
    z_len = 0.12
    grid = _cylinder_grid(radius_m=r_max, length_m=z_len, nr=60, nz=120)
    r = grid.r_m
    z = grid.z_m
    r0 = 0.01
    z0 = 0.06
    i_loop = 10.0  # A

    # Place a narrow Gaussian current ring whose cross-sectional integral is exactly I_loop
    sigma = 1.5 * grid.dr_m
    rr, zz = np.meshgrid(r, z, indexing="ij")
    raw = np.exp(-0.5 * (((rr - r0) / sigma) ** 2 + ((zz - z0) / sigma) ** 2))
    raw[0, :] = 0.0
    # Cross-sectional integral int J_theta dr dz
    dr_w = np.full(grid.radial_cells + 1, grid.dr_m)
    dr_w[0] = 0.5 * grid.dr_m
    dr_w[-1] = 0.5 * grid.dr_m
    dz_w = np.full(grid.axial_cells + 1, grid.dz_m)
    dz_w[0] = 0.5 * grid.dz_m
    dz_w[-1] = 0.5 * grid.dz_m
    current_integral = float(np.sum(raw * dr_w[:, None] * dz_w[None, :]))
    j_theta = raw * (i_loop / current_integral)

    solver = DarwinEMSolver(grid, DarwinEMConfig(enabled=True, boundary_mode="dirichlet"))
    res = solver.solve(None, j_theta, None)

    # Exact Biot-Savart on-axis field: B_z(0, z) = mu_0 * I * r0^2 / (2 * (r0^2 + (z - z0)^2)^(3/2))
    bz_exact_axis = (MU_0_H_PER_M * i_loop * r0**2) / (2.0 * (r0**2 + (z - z0) ** 2) ** 1.5)
    # Compare across the central zone |z - z0| <= 2.5 * r0 (well away from outer box walls)
    central = np.abs(z - z0) <= 2.5 * r0
    rel_l2 = float(
        np.linalg.norm(res.b_z_self[0, central] - bz_exact_axis[central])
        / np.linalg.norm(bz_exact_axis[central])
    )
    assert rel_l2 < 0.04  # finite-width Gaussian ring + finite box agrees within ~2-3%

    # Discrete div(B_self) vanishes to machine precision everywhere even for full 2D loop
    div_b = divergence_b_rz_cpu(grid, res.b_r_self, res.b_z_self)
    scale = res.max_b_self_t / min(grid.dr_m, grid.dz_m)
    assert float(np.max(np.abs(div_b))) < 1.0e-12 * scale


@pytest.mark.parametrize("boundary_mode", ["open", "dirichlet"])
def test_2d_divergence_free_to_machine_precision(boundary_mode: str) -> None:
    grid = _cylinder_grid(radius_m=0.01, length_m=0.03, nr=32, nz=48)
    rr, zz = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")
    j_theta = 1.0e5 * np.sin(pi * rr / 0.01) * np.exp(-(((zz - 0.015) / 0.006) ** 2))

    solver = DarwinEMSolver(
        grid,
        DarwinEMConfig(enabled=True, boundary_mode=boundary_mode),  # type: ignore[arg-type]
    )
    res = solver.solve(None, j_theta, None)
    assert float(np.max(np.abs(res.b_r_self))) > 0.0
    assert float(np.max(np.abs(res.b_z_self))) > 0.0
    assert np.all(res.a_theta[0, :] == 0.0)
    assert np.all(res.b_r_self[0, :] == 0.0)

    div_b = divergence_b_rz_cpu(grid, res.b_r_self, res.b_z_self)
    scale = res.max_b_self_t / min(grid.dr_m, grid.dz_m)
    assert float(np.max(np.abs(div_b))) < 1.0e-12 * scale


# ---------------------------------------------------------------------------
# 4. Exact Faraday's law test & implicit skin-depth Helmholtz stabilisation
# ---------------------------------------------------------------------------


def test_faraday_law_exact_curl_e_equals_minus_db_dt() -> None:
    grid = _cylinder_grid(radius_m=0.01, length_m=0.03, nr=24, nz=36)
    rr, zz = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")
    j_profile = 5.0e4 * (rr / 0.01) * np.exp(-(((zz - 0.015) / 0.005) ** 2))

    dt = 2.0e-9  # 2 ns
    omega = 2.0 * pi * 1.0e7  # 10 MHz oscillation
    solver = DarwinEMSolver(grid, DarwinEMConfig(enabled=True))

    res0 = solver.solve(None, j_profile * np.sin(0.0), None, dt_s=dt)
    res1 = solver.solve(None, j_profile * np.sin(omega * dt), None, dt_s=dt)
    res2 = solver.solve(None, j_profile * np.sin(2.0 * omega * dt), None, dt_s=dt)

    for prev_res, curr_res in ((res0, res1), (res1, res2)):
        curl_e_r, curl_e_z = curl_a_theta_cpu(grid, curr_res.e_theta_ind)
        db_r_dt = (curr_res.b_r_self - prev_res.b_r_self) / dt
        db_z_dt = (curr_res.b_z_self - prev_res.b_z_self) / dt

        err_r = float(np.max(np.abs(curl_e_r + db_r_dt)))
        err_z = float(np.max(np.abs(curl_e_z + db_z_dt)))
        scale_r = max(float(np.max(np.abs(db_r_dt))), 1.0)
        scale_z = max(float(np.max(np.abs(db_z_dt))), 1.0)
        assert err_r < 1.0e-12 * scale_r
        assert err_z < 1.0e-12 * scale_z
        assert float(np.max(np.abs(curr_res.e_theta_ind))) > 0.0


def test_implicit_skin_depth_helmholtz_stabilisation() -> None:
    grid = _cylinder_grid(radius_m=0.01, length_m=0.02, nr=24, nz=24)
    rr, zz = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")
    j_step = 1.0e5 * np.sin(pi * rr / 0.01) * np.exp(-(((zz - 0.01) / 0.004) ** 2))
    dt = 1.0e-10

    # High-density plasma (n_e = 1e20 m^-3 -> electron skin depth ~ 0.53 mm << 10 mm channel)
    n_e_uniform = 1.0e20
    sigma_scalar = collisionless_plasma_conductivity(n_e_uniform, dt)
    sigma_field = collisionless_plasma_conductivity(
        n_e_uniform * (0.2 + 0.8 * np.exp(-(((zz - 0.01) / 0.005) ** 2))),
        dt,
    )

    solver_explicit = DarwinEMSolver(grid, DarwinEMConfig(enabled=True))
    solver_scalar = DarwinEMSolver(grid, DarwinEMConfig(enabled=True))
    solver_array = DarwinEMSolver(grid, DarwinEMConfig(enabled=True))

    res_exp = solver_explicit.solve(None, j_step, None, dt_s=dt)
    res_sca = solver_scalar.solve(None, j_step, None, dt_s=dt, sigma_p_s_per_m=sigma_scalar)
    res_arr = solver_array.solve(None, j_step, None, dt_s=dt, sigma_p_s_per_m=sigma_field)

    # Lenz's-law skin-depth screening reduces inductive jump |dA_theta| and |E_theta|
    assert float(np.max(np.abs(res_sca.a_theta))) < float(np.max(np.abs(res_exp.a_theta)))
    assert float(np.max(np.abs(res_sca.e_theta_ind))) < float(np.max(np.abs(res_exp.e_theta_ind)))
    assert float(np.max(np.abs(res_arr.a_theta))) < float(np.max(np.abs(res_exp.a_theta)))

    # Discrete Faraday's law STILL holds to machine precision with Helmholtz stabilisation!
    for res_h in (res_sca, res_arr):
        curl_e_r, curl_e_z = curl_a_theta_cpu(grid, res_h.e_theta_ind)
        db_r_dt = res_h.b_r_self / dt
        db_z_dt = res_h.b_z_self / dt
        assert float(np.max(np.abs(curl_e_r + db_r_dt))) < 1.0e-12 * float(np.max(np.abs(db_r_dt)))
        assert float(np.max(np.abs(curl_e_z + db_z_dt))) < 1.0e-12 * float(np.max(np.abs(db_z_dt)))

    # Exact steady-state preservation: starting from equilibrium A_theta^n, same J_theta gives E_theta == 0
    solver_steady = DarwinEMSolver(grid, DarwinEMConfig(enabled=True))
    res_eq = solver_steady.solve(None, j_step, None, dt_s=dt)
    res_next = solver_steady.solve(None, j_step, None, dt_s=dt, sigma_p_s_per_m=sigma_scalar)
    assert float(np.max(np.abs(res_next.a_theta - res_eq.a_theta))) < 1.0e-14 * float(np.max(np.abs(res_eq.a_theta)))
    assert float(np.max(np.abs(res_next.e_theta_ind))) < 1.0e-14 * float(np.max(np.abs(res_eq.e_theta_ind)))


# ---------------------------------------------------------------------------
# 5. Zero-current limit, disabled switch, damping, clamping & CFT-scale test
# ---------------------------------------------------------------------------


def test_zero_current_disabled_damping_and_clamping() -> None:
    grid = _cylinder_grid(radius_m=0.005, length_m=0.02, nr=20, nz=20)
    zeros = np.zeros(grid.node_shape, dtype=np.float64)

    # Zero-current limit gives exact zeros
    solver = DarwinEMSolver(grid, DarwinEMConfig(enabled=True))
    res_zero = solver.solve(zeros, zeros, zeros, dt_s=1.0e-10)
    assert isinstance(res_zero, DarwinFieldResult)
    assert res_zero.magnetic_energy_j == 0.0
    assert res_zero.max_b_self_t == 0.0
    assert res_zero.clamped_nodes == 0
    for arr in (res_zero.a_theta, res_zero.b_r_self, res_zero.b_theta_self, res_zero.b_z_self, res_zero.e_theta_ind):
        assert np.all(arr == 0.0)

    # Disabled config returns exact zeros even with huge currents
    huge_j = np.full(grid.node_shape, 1.0e8, dtype=np.float64)
    solver_off = DarwinEMSolver(grid, DarwinEMConfig(enabled=False))
    res_off = solver_off.solve(huge_j, huge_j, huge_j, dt_s=1.0e-10)
    assert res_off.max_b_self_t == 0.0
    assert res_off.magnetic_energy_j == 0.0

    # Damping alpha = 0.5 smooths first step to half amplitude
    j_z = np.full(grid.node_shape, 1.0e4, dtype=np.float64)
    s_full = DarwinEMSolver(grid, DarwinEMConfig(enabled=True, damping_alpha=1.0))
    s_damp = DarwinEMSolver(grid, DarwinEMConfig(enabled=True, damping_alpha=0.5))
    r_full = s_full.solve(None, None, j_z)
    r_damp1 = s_damp.solve(None, None, j_z)
    r_damp2 = s_damp.solve(None, None, j_z)
    assert np.allclose(r_damp1.b_theta_self, 0.5 * r_full.b_theta_self, rtol=1.0e-13)
    assert np.allclose(r_damp2.b_theta_self, 0.75 * r_full.b_theta_self, rtol=1.0e-13)

    # Safety clamp caps |B_self| at max_b_self_t
    s_cap = DarwinEMSolver(grid, DarwinEMConfig(enabled=True, max_b_self_t=1.0e-4))
    r_cap = s_cap.solve(None, None, np.full(grid.node_shape, 1.0e7, dtype=np.float64))
    assert r_cap.clamped_nodes > 0
    assert r_cap.max_b_self_t <= 1.0e-4 + 1.0e-15


def test_cft_scale_discharge_sub_millitesla_diamagnetic_perturbation() -> None:
    # Realistic CFT channel: R = 4 mm bore, L = 24 mm length, I_d = 1 A, I_Hall = 5 A
    r_bore = 4.0e-3
    l_chan = 24.0e-3
    grid = _cylinder_grid(radius_m=r_bore, length_m=l_chan, nr=32, nz=48)
    r = grid.r_m
    z = grid.z_m
    rr, zz = np.meshgrid(r, z, indexing="ij")

    # Axial discharge current I_d = 1 A distributed uniformly across channel cross section
    i_discharge = 1.0
    j_z = np.full(grid.node_shape, i_discharge / (pi * r_bore**2), dtype=np.float64)

    # Azimuthal Hall current I_Hall = 5 A (negative sign for diamagnetic electron drift)
    # localised in the acceleration zone near z = 18 mm, axial FWHM ~ 6 mm
    i_hall = -5.0
    raw_jt = np.sin(pi * rr / r_bore) * np.exp(-0.5 * ((zz - 0.018) / 0.003) ** 2)
    raw_jt[0, :] = 0.0
    dr_w = np.full(grid.radial_cells + 1, grid.dr_m)
    dr_w[0] = 0.5 * grid.dr_m
    dr_w[-1] = 0.5 * grid.dr_m
    dz_w = np.full(grid.axial_cells + 1, grid.dz_m)
    dz_w[0] = 0.5 * grid.dz_m
    dz_w[-1] = 0.5 * grid.dz_m
    j_theta = raw_jt * (i_hall / float(np.sum(raw_jt * dr_w[:, None] * dz_w[None, :])))

    solver = DarwinEMSolver(grid, DarwinEMConfig(enabled=True, boundary_mode="open"))
    res = solver.solve(None, j_theta, j_z, dt_s=1.0e-10)

    # Expected B_theta at wall: mu_0 * I_d / (2 * pi * R) = 2e-7 * 1 / 0.004 = 0.05 mT
    b_theta_wall_expected = MU_0_H_PER_M * i_discharge / (2.0 * pi * r_bore)
    assert np.isclose(res.b_theta_self[-1, 24], b_theta_wall_expected, rtol=1.0e-12)

    # Expected poloidal Hall self-field: sub-mT diamagnetic perturbation (~0.1 - 1.0 mT)
    assert 5.0e-5 < res.max_b_self_t < 2.0e-3
    assert res.b_z_self[0, 36] < 0.0  # diamagnetic (opposing +z) for negative J_theta
    assert res.magnetic_energy_j > 0.0

    # Superposition with external 0.1 T applied magnetic field
    b_r_ext = np.zeros(grid.node_shape, dtype=np.float64)
    b_z_ext = np.full(grid.node_shape, 0.1, dtype=np.float64)
    b_r_tot, b_t_tot, b_z_tot = combine_total_magnetic_field(b_r_ext, b_z_ext, res)
    assert np.allclose(b_r_tot, res.b_r_self)
    assert np.allclose(b_t_tot, res.b_theta_self)
    assert np.allclose(b_z_tot, b_z_ext + res.b_z_self)
    assert res.max_b_self_t / 0.1 < 0.02  # < 2% perturbation on 0.1 T CFT field


# ---------------------------------------------------------------------------
# 6. Particle current deposition conservation checks
# ---------------------------------------------------------------------------


def test_deposit_current_cpu_exact_conservation_and_ampere_closure() -> None:
    grid = _cylinder_grid(radius_m=0.008, length_m=0.024, nr=32, nz=24)
    masks = build_mesh_masks(grid)
    rng = np.random.default_rng(42)

    n_part = 500
    j_slice = 12
    z_slice = float(grid.z_m[j_slice])

    # Part A: particles placed on interior axial slice z_j ->
    # integral J_z(r, z_j) dA == sum(q * W * vz / dz) to machine precision
    r_p = np.sqrt(rng.uniform(0.0, 1.0, size=n_part)) * 0.0079
    z_p = np.full(n_part, z_slice, dtype=np.float64)
    vr_p = rng.normal(0.0, 1.0e4, size=n_part)
    vt_p = rng.normal(-2.0e5, 5.0e4, size=n_part)
    vz_p = rng.normal(5.0e4, 1.0e4, size=n_part)

    sp_e = electron_species(macro_weight=1.0e7)
    particles_slice = ParticleArrays(r_p, z_p, vr_p, vt_p, vz_p)
    j_r, j_t, j_z = deposit_current_cpu(masks, sp_e, particles_slice)

    area_r = radial_shape_areas(grid)
    expected_i_z = float(np.sum(sp_e.charge_c * sp_e.macro_weight * vz_p / grid.dz_m))
    integrated_i_z = float(np.sum(j_z[:, j_slice] * area_r))
    assert np.isclose(integrated_i_z, expected_i_z, rtol=1.0e-12, atol=0.0)

    # Exact Ampère circuital law at the outer wall r = R_max: 2 * pi * R * B_theta == mu_0 * I_z
    b_theta = ampere_b_theta_cpu(grid, j_z)
    r_max = float(grid.r_m[-1])
    circ = 2.0 * pi * r_max * float(b_theta[-1, j_slice])
    assert np.isclose(circ, MU_0_H_PER_M * expected_i_z, rtol=1.0e-12, atol=0.0)

    # Part B: general 2D particle distribution with variable weight_mult & charge_state ->
    # (1 / dz) * integral J_z dV == sum(q_eff * vz / dz) to machine precision
    z_2d = rng.uniform(grid.geometry.z_min_m + 1.0e-6, grid.geometry.z_max_m - 1.0e-6, size=n_part)
    charge_state = rng.integers(1, 3, size=n_part, dtype=np.int32)
    weight_mult = rng.uniform(0.5, 2.0, size=n_part)
    sp_i = xenon_ion_species(macro_weight=2.0e7)
    particles_2d = ParticleArrays(r_p, z_2d, vr_p, vt_p, vz_p, charge_state=charge_state, weight_mult=weight_mult)
    _, _, j_z_2d = deposit_current_cpu(masks, sp_i, particles_2d)

    q_eff = sp_i.charge_c * sp_i.macro_weight * weight_mult * charge_state.astype(np.float64)
    expected_sum_over_dz = float(np.sum(q_eff * vz_p / grid.dz_m))
    volume_integral_over_dz = float(np.sum(j_z_2d * masks.shape_volume_m3) / grid.dz_m)
    assert np.isclose(volume_integral_over_dz, expected_sum_over_dz, rtol=1.0e-12, atol=0.0)

    # Part C: co-moving quasineutral e- and Xe+ cancel to exact zero net current
    p_co = ParticleArrays(r_p, z_2d, vr_p, vt_p, vz_p)
    sp_e_same = electron_species(macro_weight=1.0e7)
    sp_i_same = xenon_ion_species(macro_weight=1.0e7)
    jr_tot, jt_tot, jz_tot = deposit_multispecies_current_cpu(
        masks, [(sp_e_same, p_co), (sp_i_same, p_co)]
    )
    assert float(np.max(np.abs(jr_tot))) == 0.0
    assert float(np.max(np.abs(jt_tot))) == 0.0
    assert float(np.max(np.abs(jz_tot))) == 0.0


def test_full_box_node_volumes_partition_cylinder() -> None:
    grid = _cylinder_grid(radius_m=0.012, length_m=0.035, nr=25, nz=30)
    vols = full_box_node_volumes(grid)
    expected = pi * 0.012**2 * 0.035
    assert np.isclose(float(np.sum(vols)), expected, rtol=1.0e-14, atol=0.0)
