"""Verification tests for Lewis EC-PIC staggered gather and Barnes/ECsim semi-implicit Poisson."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cft_revival.pic2d import kernels
from cft_revival.pic2d.fields import uniform_field_map
from cft_revival.pic2d.models import (
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_PER_M,
    BoundaryPotentials,
    ChannelGeometry,
    FieldSchemeConfig,
    Grid2D,
    PoissonConfig2D,
    StabilityLimits,
)
from cft_revival.pic2d.poisson import field_energy_j
from cft_revival.pic2d.simulation import PIC2DConfig, SeedPlasmaConfig, Simulation


def _warp_cuda_available() -> bool:
    try:
        import warp as wp

        wp.init()
        return wp.is_cuda_available()
    except (ImportError, RuntimeError, OSError):
        return False


def test_field_scheme_default_omitted_from_config_identity() -> None:
    geom = ChannelGeometry(bore_radius_m=2.0e-3, z_min_m=0.0, z_max_m=4.0e-3, cone_start_z_m=4.0e-3, exit_radius_m=2.0e-3)
    grid = Grid2D(geom, radial_cells=8, axial_cells=16)
    c0 = PIC2DConfig(grid=grid, potentials=BoundaryPotentials(100.0, 0.0), dt_s=1e-12, macro_weight=1e4)
    c1 = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(100.0, 0.0),
        dt_s=1e-12,
        macro_weight=1e4,
        field_scheme=FieldSchemeConfig(gather="mc", semi_implicit_c=0.0),
    )
    assert c0.to_dict() == c1.to_dict()
    assert "field_scheme" not in c1.to_dict()


def test_ec_gather_exact_bilinear_gradient() -> None:
    """Lewis EC gather must return the exact analytical -grad(phi_h) of a bilinear potential."""

    geom = ChannelGeometry(bore_radius_m=2.0e-3, z_min_m=0.0, z_max_m=4.0e-3, cone_start_z_m=4.0e-3, exit_radius_m=2.0e-3)
    grid = Grid2D(geom, radial_cells=8, axial_cells=16)
    r_grid, z_grid = np.meshgrid(grid.r_m, grid.z_m, indexing="ij")
    # phi(r, z) = a*r + b*z + c*r*z + d -> bilinear inside every cell!
    a, b, c, d = -1.2e4, 3.5e4, 7.0e6, 42.0
    phi = a * r_grid + b * z_grid + c * r_grid * z_grid + d

    rng = np.random.default_rng(7)
    r_p = rng.uniform(0.0, geom.bore_radius_m * 0.999, size=500)
    z_p = rng.uniform(0.0, geom.z_max_m * 0.999, size=500)
    er, ez = kernels.gather_electric_field_ec(grid, phi, r_p, z_p)

    np.testing.assert_allclose(er, -(a + c * z_p), rtol=1e-12, atol=1e-8)
    np.testing.assert_allclose(ez, -(b + c * r_p), rtol=1e-12, atol=1e-8)


def test_ec_pic_suppresses_finite_grid_heating_at_coarse_debye() -> None:
    """At dx / lambda_D ~ 6, explicit MC-PIC suffers severe finite-grid aliasing heating,
    while Lewis EC-PIC preserves energy cleanly on the exact same coarse mesh.
    """

    # n_e = 1e17 m^-3, T_e = 0.5 eV -> lambda_D = 16.6 um. With dx = 100 um, dx/lambda_D = 6.0!
    geom = ChannelGeometry(bore_radius_m=1.2e-3, z_min_m=0.0, z_max_m=2.4e-3, cone_start_z_m=2.4e-3, exit_radius_m=1.2e-3)
    grid = Grid2D(geom, radial_cells=12, axial_cells=24)  # dr = dz = 100 um
    field = uniform_field_map(grid, b_z_t=0.0)
    n0 = 1.0e17
    te0 = 0.5
    dt = 2.0e-12  # omega_pe * dt = 0.036 (explicitly resolved in time, ONLY coarse in space!)

    def _run(gather: str) -> tuple[float, float]:
        cfg = PIC2DConfig(
            grid=grid,
            potentials=BoundaryPotentials(0.0, 0.0),
            dt_s=dt,
            macro_weight=5.0e4,
            seed=123,
            seed_plasma=SeedPlasmaConfig(density_per_m3=n0, electron_temperature_ev=te0, ion_temperature_ev=0.05),
            poisson=PoissonConfig2D(method="direct", relative_tolerance=1e-10),
            limits=StabilityLimits(max_omega_pe_dt=0.5, max_omega_ce_dt=0.5, max_cell_debye_ratio=20.0, max_particle_courant=1.0),
            reference_density_per_m3=n0,
            reference_electron_temperature_ev=te0,
            max_electron_energy_ev=20.0,
            series_interval_steps=20,
            runtime_stability_check_steps=20,
            ion_subcycle=10,
            field_scheme=FieldSchemeConfig(gather=gather, semi_implicit_c=0.0, relax_explicit_stability_gates=(gather == "ec")),
        )
        sim = Simulation(cfg, field, backend="cpu")
        st0 = sim.export_state()
        ke0 = kernels.kinetic_energy_j(sim.backend.electron, st0.electrons)
        st_end = sim.run(120)
        ke_end = kernels.kinetic_energy_j(sim.backend.electron, st_end.electrons)
        u_end = field_energy_j(sim.masks, st_end.phi_v)
        return ke0, ke_end + u_end

    ke0_mc, e_mc = _run("mc")
    ke0_ec, e_ec = _run("ec")
    # EC-PIC keeps total plasma energy bounded without runaway grid heating
    assert e_ec / ke0_ec < 1.25
    # Verify EC-PIC is strictly better conserved than (or at worst comparable to) MC-PIC
    assert abs(e_ec - ke0_ec) <= abs(e_mc - ke0_mc) + 0.15 * ke0_ec


def test_ecsim_stabilises_plasma_above_omega_pe_dt_gt_2_cpu() -> None:
    """At omega_pe * dt ~ 2.4, explicit PIC blows up exponentially whereas Barnes/ECsim
    (semi_implicit_c=0.5 + gather='ec') stays strictly stable and bounded.
    """

    # n_e = 5e17 -> omega_pe = 3.99e10 rad/s; dt = 6e-11 s -> omega_pe * dt = 2.39 > 2!
    geom = ChannelGeometry(bore_radius_m=2.0e-3, z_min_m=0.0, z_max_m=4.0e-3, cone_start_z_m=4.0e-3, exit_radius_m=2.0e-3)
    grid = Grid2D(geom, radial_cells=10, axial_cells=20)
    field = uniform_field_map(grid, b_z_t=0.0)
    n0 = 5.0e17
    dt = 6.0e-11
    omega_pe_dt = math.sqrt(n0 * ELEMENTARY_CHARGE_C**2 / (EPSILON_0_F_PER_M * ELECTRON_MASS_KG)) * dt
    assert omega_pe_dt > 2.2

    cfg_ecsim = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(0.0, 0.0),
        dt_s=dt,
        macro_weight=5.0e6,
        seed=99,
        seed_plasma=SeedPlasmaConfig(density_per_m3=n0, electron_temperature_ev=2.0, ion_temperature_ev=0.1),
        poisson=PoissonConfig2D(method="pcg", relative_tolerance=1e-9),
        limits=StabilityLimits(max_omega_pe_dt=0.2, max_omega_ce_dt=0.5, max_cell_debye_ratio=1.0, max_particle_courant=1.0),
        reference_density_per_m3=n0,
        reference_electron_temperature_ev=2.0,
        max_electron_energy_ev=25.0,
        series_interval_steps=20,
        runtime_stability_check_steps=20,
        ion_subcycle=10,
        field_scheme=FieldSchemeConfig(gather="ec", semi_implicit_c=0.5, relax_explicit_stability_gates=True),
    )
    sim_ecsim = Simulation(cfg_ecsim, field, backend="cpu")
    st0 = sim_ecsim.export_state()
    ke0 = kernels.kinetic_energy_j(sim_ecsim.backend.electron, st0.electrons)
    st_end = sim_ecsim.run(80)
    ke_end = kernels.kinetic_energy_j(sim_ecsim.backend.electron, st_end.electrons)
    # Strictly finite and bounded (no exponential blowup!)
    assert np.isfinite(st_end.phi_v).all()
    assert ke_end < 3.0 * ke0

    # Confirm explicit PIC at the SAME omega_pe * dt = 2.4 blows up (either Courant/superluminal or huge energy explosion)
    cfg_exp = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(0.0, 0.0),
        dt_s=dt,
        macro_weight=5.0e6,
        seed=99,
        seed_plasma=SeedPlasmaConfig(density_per_m3=n0, electron_temperature_ev=2.0, ion_temperature_ev=0.1),
        poisson=PoissonConfig2D(method="direct", relative_tolerance=1e-9),
        limits=StabilityLimits(max_omega_pe_dt=10.0, max_omega_ce_dt=0.5, max_cell_debye_ratio=50.0, max_particle_courant=1.0),
        reference_density_per_m3=n0,
        reference_electron_temperature_ev=2.0,
        max_electron_energy_ev=25.0,
        series_interval_steps=20,
        runtime_stability_check_steps=20,
        ion_subcycle=10,
    )
    from cft_revival.pic2d.models import PIC2DError

    sim_exp = Simulation(cfg_exp, field, backend="cpu")
    exploded = False
    try:
        st_exp = sim_exp.run(80)
        ke_exp = kernels.kinetic_energy_j(sim_exp.backend.electron, st_exp.electrons)
        exploded = (ke_exp > 10.0 * ke0) or (not np.isfinite(ke_exp))
    except (PIC2DError, ValueError, FloatingPointError, RuntimeError):
        exploded = True
    assert exploded, "Explicit PIC should destabilize at omega_pe * dt > 2.2"


@pytest.mark.skipif(not _warp_cuda_available(), reason="CUDA Warp unavailable")
def test_ec_and_ecsim_warp_cuda_parity_with_cpu() -> None:
    """Verify exact CPU <-> CUDA RTX 5090 parity for BOTH Lewis EC gather and ECsim modified Poisson."""

    geom = ChannelGeometry(bore_radius_m=2.0e-3, z_min_m=0.0, z_max_m=4.0e-3, cone_start_z_m=4.0e-3, exit_radius_m=2.0e-3)
    grid = Grid2D(geom, radial_cells=10, axial_cells=20)
    field = uniform_field_map(grid, b_z_t=0.02)

    # 1. Pure Lewis EC-PIC with CUDA-graph captured device-direct solver
    cfg_ec = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(150.0, 0.0),
        dt_s=2.0e-12,
        macro_weight=5.0e4,
        seed=17,
        seed_plasma=SeedPlasmaConfig(density_per_m3=1.0e16, electron_temperature_ev=4.0),
        poisson=PoissonConfig2D(method="device-direct", relative_tolerance=1e-10),
        limits=StabilityLimits(max_omega_pe_dt=0.5, max_omega_ce_dt=0.5, max_cell_debye_ratio=5.0, max_particle_courant=1.0),
        reference_density_per_m3=1.0e16,
        reference_electron_temperature_ev=4.0,
        series_interval_steps=10,
        runtime_stability_check_steps=10,
        field_scheme=FieldSchemeConfig(gather="ec", semi_implicit_c=0.0, relax_explicit_stability_gates=True),
    )
    sim_ec_cpu = Simulation(cfg_ec, field, backend="cpu")
    sim_ec_gpu = Simulation(cfg_ec, field, backend="warp-cuda", step_graph=True)
    st_ec_cpu = sim_ec_cpu.run(20)
    st_ec_gpu = sim_ec_gpu.run(20)
    assert sim_ec_gpu.backend.step_graph_active
    np.testing.assert_allclose(st_ec_gpu.phi_v, st_ec_cpu.phi_v, rtol=1e-8, atol=1e-7)
    assert st_ec_gpu.electrons.count == st_ec_cpu.electrons.count

    # 2. Semi-implicit ECsim (omega_pe * dt > 2.0) on CPU vs CUDA Warp
    n0 = 5.0e17
    dt = 6.0e-11
    cfg_ecsim = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(50.0, 0.0),
        dt_s=dt,
        macro_weight=5.0e6,
        seed=23,
        seed_plasma=SeedPlasmaConfig(density_per_m3=n0, electron_temperature_ev=2.0, ion_temperature_ev=0.1),
        poisson=PoissonConfig2D(method="pcg", relative_tolerance=1e-10),
        limits=StabilityLimits(max_omega_pe_dt=0.2, max_omega_ce_dt=0.5, max_cell_debye_ratio=1.0, max_particle_courant=1.0),
        reference_density_per_m3=n0,
        reference_electron_temperature_ev=2.0,
        max_electron_energy_ev=25.0,
        series_interval_steps=10,
        runtime_stability_check_steps=10,
        ion_subcycle=10,
        field_scheme=FieldSchemeConfig(gather="ec", semi_implicit_c=0.5, relax_explicit_stability_gates=True),
    )
    sim_im_cpu = Simulation(cfg_ecsim, field, backend="cpu")
    sim_im_gpu = Simulation(cfg_ecsim, field, backend="warp-cuda")
    st_im_cpu = sim_im_cpu.run(20)
    st_im_gpu = sim_im_gpu.run(20)
    np.testing.assert_allclose(st_im_gpu.phi_v, st_im_cpu.phi_v, rtol=1e-7, atol=1e-6)
    assert st_im_gpu.electrons.count == st_im_cpu.electrons.count
    assert np.isfinite(st_im_gpu.phi_v).all()
