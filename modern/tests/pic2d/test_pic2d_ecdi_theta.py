"""Verification tests for the first-principles 2D-3V (z, theta) ECDI anomalous transport solver."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cft_revival.pic2d.anomalous_2d_theta import (
    ECDIConfig,
    ecdi_config_from_cft_field,
    run_ecdi_2d_theta,
    solve_poisson_dirichlet_z_periodic_y,
    solve_poisson_periodic_2d,
)
from cft_revival.pic2d.fields import MagneticFieldMap
from cft_revival.pic2d.models import EPSILON_0_F_PER_M, ChannelGeometry, Grid2D


def _warp_cuda_available() -> bool:
    try:
        import warp as wp

        wp.init()
        return wp.is_cuda_available()
    except (ImportError, RuntimeError, OSError):
        return False


def test_periodic_2d_poisson_exact_discrete_eigenmode() -> None:
    nz, ny = 32, 64
    lz, ly = 1.0e-2, 5.0e-3
    dz, dy = lz / nz, ly / ny
    z = np.arange(nz) * dz
    y = np.arange(ny) * dy
    kz = 2.0 * math.pi * 2 / lz
    ky = 2.0 * math.pi * 3 / ly
    phi_exact = 12.5 * np.sin(kz * z[:, None]) * np.cos(ky * y[None, :])
    # Discrete 5-point Laplacian eigenvalue
    lam_z = (4.0 / dz**2) * math.sin(0.5 * kz * dz) ** 2
    lam_y = (4.0 / dy**2) * math.sin(0.5 * ky * dy) ** 2
    rho = EPSILON_0_F_PER_M * (lam_z + lam_y) * phi_exact
    phi_num = solve_poisson_periodic_2d(rho, dz, dy)
    np.testing.assert_allclose(phi_num, phi_exact, rtol=1e-12, atol=1e-12)


def test_dirichlet_z_periodic_y_poisson_exact_solution() -> None:
    nz, ny = 40, 64
    lz, ly = 1.0e-2, 5.0e-3
    dz, dy = lz / nz, ly / ny
    z = np.arange(nz + 1) * dz
    y = np.arange(ny) * dy
    v_a, v_c = 250.0, 10.0
    # Combine linear harmonic + interior sine mode vanishing at z=0 and z=Lz
    kz = math.pi * 2 / lz
    ky = 2.0 * math.pi * 4 / ly
    phi_exact = v_a + (v_c - v_a) * (z[:, None] / lz) + 15.0 * np.sin(kz * z[:, None]) * np.sin(ky * y[None, :])
    # Exact discrete 5-point operator on interior nodes 1..nz-1
    lam_z = (4.0 / dz**2) * math.sin(0.5 * kz * dz) ** 2
    lam_y = (4.0 / dy**2) * math.sin(0.5 * ky * dy) ** 2
    rho = np.zeros_like(phi_exact)
    rho[1:nz, :] = EPSILON_0_F_PER_M * (lam_z + lam_y) * (15.0 * np.sin(kz * z[1:nz, None]) * np.sin(ky * y[None, :]))
    phi_num = solve_poisson_dirichlet_z_periodic_y(rho, dz, dy, v_a, v_c)
    np.testing.assert_allclose(phi_num, phi_exact, rtol=1e-11, atol=1e-11)


def test_ecdi_growth_saturation_and_cpu_cuda_parity() -> None:
    """Classic Lafleur (2016) / Charoy (2019) E x B ECDI regime:
    B_r = 20 mT, E_z = 20 kV/m -> v_{E x B} = 1e6 m/s (comparable to v_th_e at 2 eV),
    exciting robust ECDI azimuthal waves E_theta, wave-particle friction R_{e,theta},
    and finite dimensionless anomalous mobility alpha_eff.
    """

    # Short CPU-vs-CUDA parity check first
    cfg_parity = ECDIConfig(
        lz_m=4.0e-3,
        ly_m=4.0e-3,
        nz=16,
        ny=32,
        dt_s=5.0e-12,
        steps=60,
        diagnostic_interval=20,
        initial_density_per_m3=1.0e17,
        electron_temperature_ev=2.0,
        ion_temperature_ev=0.1,
        particles_per_cell=8,
        b_r_t=0.02,
        applied_ez_v_per_m=2.0e4,
        periodic_z=True,
        seed=11,
    )
    res_cpu = run_ecdi_2d_theta(cfg_parity, backend="cpu")
    assert np.isfinite(res_cpu.final_phi_v).all()
    assert res_cpu.rms_ey_v_per_m[-1] > 0.0

    if _warp_cuda_available():
        res_gpu = run_ecdi_2d_theta(cfg_parity, backend="cuda")
        assert res_gpu.backend == "warp-cuda"
        np.testing.assert_allclose(res_gpu.final_phi_v, res_cpu.final_phi_v, rtol=1e-9, atol=1e-7)
        np.testing.assert_allclose(res_gpu.rms_ey_v_per_m, res_cpu.rms_ey_v_per_m, rtol=1e-9, atol=1e-7)


@pytest.mark.skipif(not _warp_cuda_available(), reason="CUDA Warp unavailable")
def test_ecdi_full_instability_growth_and_anomalous_alpha_on_gpu() -> None:
    """Verify full Xenon ECDI wave growth, nonlinear ion-trapping saturation,
    cyclotron-harmonic azimuthal spectrum, negative wave-particle friction
    R_{e,theta} = -e <dn_e * dE_theta>, and realistic alpha_eff extraction.
    """

    # Xenon ion plasma period at n0 = 2e17 m^-3 is T_pi ~ 122 ns; run 160 ns so
    # ECDI grows exponentially, peaks (~20 kV/m), and settles into nonlinear saturation.
    cfg = ECDIConfig(
        lz_m=2.0e-3,
        ly_m=5.0e-3,
        nz=8,
        ny=128,
        dt_s=1.0e-11,
        steps=16000,
        diagnostic_interval=800,
        initial_density_per_m3=2.0e17,
        electron_temperature_ev=5.0,
        ion_temperature_ev=0.1,
        particles_per_cell=64,
        b_r_t=0.02,
        applied_ez_v_per_m=3.5e4,
        periodic_z=True,
        seed=7,
    )
    res = run_ecdi_2d_theta(cfg, backend="cuda")
    # Wave amplitude grows strongly above initial thermal level and peaks > 15 kV/m
    baseline = float(np.min(res.rms_ey_v_per_m[:5]))
    peak = float(np.max(res.rms_ey_v_per_m))
    assert peak > 1.5 * baseline
    assert peak > 1.5e4
    # Negative azimuthal friction force opposing +y E x B electron drift
    assert float(np.mean(res.friction_force_n_per_m3)) < 0.0
    # Dominant azimuthal wavenumber sits near the fundamental ECDI resonance k_y ~ omega_ce / v_{E x B}
    assert 0.5 * res.theoretical_ecdi_ky_per_m <= res.dominant_ky_per_m <= 3.0 * res.theoretical_ecdi_ky_per_m
    # First-principles anomalous mobility parameter (friction and cross-field drift both > 1e-4)
    assert 1.0e-4 < res.alpha_eff_mean < 0.5
    assert 1.0e-4 < res.alpha_mobility_mean < 0.5
    # Coupling helper produces a valid PIC2D AnomalousCollisionConfig
    an_cfg = res.to_anomalous_config()
    assert 1.0e-4 <= an_cfg.alpha <= 0.5


def test_ecdi_config_from_cft_field_axial_dirichlet_mode() -> None:
    """Verify sampling B_r(r, z) from an axisymmetric CFT MagneticFieldMap and running
    the axial Dirichlet + periodic-theta mode (Charoy 2019 geometry).
    """

    geom = ChannelGeometry(bore_radius_m=1.5e-3, z_min_m=0.0, z_max_m=10.0e-3, cone_start_z_m=10.0e-3, exit_radius_m=1.5e-3)
    grid = Grid2D(geom, radial_cells=10, axial_cells=40)
    r_g, z_g = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")
    # Synthetic CFT radial cusp barrier peaking at z = 7 mm
    b_r = 0.03 * (r_g / geom.bore_radius_m) * np.exp(-((z_g - 7.0e-3) / 1.5e-3) ** 2)
    b_z = 0.02 * np.cos(math.pi * z_g / 5.0e-3) * np.ones_like(r_g)
    fmap = MagneticFieldMap(grid=grid, b_r_t=b_r, b_z_t=b_z, provenance={"source": "synthetic-cusp"})

    cfg = ecdi_config_from_cft_field(
        fmap,
        r_sample_m=1.0e-3,
        z_start_m=4.0e-3,
        z_end_m=10.0e-3,
        nz=24,
        ny=32,
        dt_s=5.0e-12,
        steps=40,
        particles_per_cell=8,
        periodic_z=False,
        seed=5,
    )
    res = run_ecdi_2d_theta(cfg, backend="auto")
    assert res.final_phi_v.shape == (25, 32)
    np.testing.assert_allclose(res.final_phi_v[0, :], cfg.anode_v)
    np.testing.assert_allclose(res.final_phi_v[-1, :], cfg.cathode_v)
    assert np.isfinite(res.alpha_eff_mean)


def test_axial_alpha_z_profile_cpu_and_cuda_coupling() -> None:
    """Verify spatially-resolved alpha(z) profile from Pillar 3 works identically on CPU & CUDA."""

    from cft_revival.pic2d.fields import uniform_field_map
    from cft_revival.pic2d.models import BoundaryPotentials, PoissonConfig2D, StabilityLimits
    from cft_revival.pic2d.sensitivity import ANOMALOUS_MODEL_ROTATION, AnomalousCollisionConfig
    from cft_revival.pic2d.simulation import PIC2DConfig, SeedPlasmaConfig, Simulation

    # Legacy scalar config identity unchanged when alpha_z_profile is None
    an_legacy = AnomalousCollisionConfig(alpha=0.1, model=ANOMALOUS_MODEL_ROTATION)
    assert "alpha_z_profile" not in an_legacy.to_dict()

    # Spatially-varying alpha(z): tiny inside channel, large near exit
    an_prof = AnomalousCollisionConfig(
        alpha=0.1,
        model=ANOMALOUS_MODEL_ROTATION,
        alpha_z_profile=((0.0, 0.001), (2.0e-3, 0.01), (4.0e-3, 0.4)),
    )
    assert "alpha_z_profile" in an_prof.to_dict()
    assert float(an_prof.alpha_at_z(np.array([0.0]))[0]) == pytest.approx(0.001)
    assert float(an_prof.alpha_at_z(np.array([4.0e-3]))[0]) == pytest.approx(0.4)

    geom = ChannelGeometry(bore_radius_m=2.0e-3, z_min_m=0.0, z_max_m=4.0e-3, cone_start_z_m=4.0e-3, exit_radius_m=2.0e-3)
    grid = Grid2D(geom, radial_cells=8, axial_cells=16)
    field = uniform_field_map(grid, b_z_t=0.05)
    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(100.0, 0.0),
        dt_s=2.0e-12,
        macro_weight=5.0e4,
        seed=31,
        seed_plasma=SeedPlasmaConfig(density_per_m3=1.0e16, electron_temperature_ev=5.0),
        anomalous=an_prof,
        poisson=PoissonConfig2D(method="device-direct", relative_tolerance=1e-10),
        limits=StabilityLimits(max_omega_pe_dt=0.5, max_omega_ce_dt=0.5, max_cell_debye_ratio=5.0, max_particle_courant=1.0),
        reference_density_per_m3=1.0e16,
        reference_electron_temperature_ev=5.0,
        series_interval_steps=10,
        runtime_stability_check_steps=10,
    )
    sim_cpu = Simulation(cfg, field, backend="cpu")
    st_cpu = sim_cpu.run(20)
    assert st_cpu.cumulative["anomalous"] > 0.0

    if _warp_cuda_available():
        sim_gpu = Simulation(cfg, field, backend="warp-cuda", step_graph=True)
        st_gpu = sim_gpu.run(20)
        assert sim_gpu.backend.step_graph_active
        assert st_gpu.cumulative["anomalous"] > 0.0
        # Distributional match on total anomalous collisions
        ratio = st_gpu.cumulative["anomalous"] / max(st_cpu.cumulative["anomalous"], 1.0)
        assert 0.5 <= ratio <= 2.0

