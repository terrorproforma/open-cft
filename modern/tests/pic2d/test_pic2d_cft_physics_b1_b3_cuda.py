"""End-to-end RTX 5090 CUDA integration tests for Section B1–B3 CFT physics upgrades.

Verifies:
- B1: Local ECDI anomalous transport closure ``alpha(r, z, t)`` inside ``step_graph=True``
- B2: Ceramic channel sputtering & breakthrough lifetime accumulator (both with and without ion SEE)
- B3: Anode RLC filter + cathode keeper external circuit with in-place GPU Dirichlet boundary updates
- Combined full-stack CFT simulation (ECsim-MG + TSC + Floating Ceramic + B1 + B2 + B3)
"""

from __future__ import annotations

import numpy as np
import pytest

from cft_revival.pic2d.ecdi_closure import LocalECDIConfig
from cft_revival.pic2d.external_circuit import ExternalCircuitConfig
from cft_revival.pic2d.fields import MagneticFieldMap
from cft_revival.pic2d.models import (
    BoundaryPotentials,
    ChannelGeometry,
    DielectricWallConfig,
    FieldSchemeConfig,
    Grid2D,
    PoissonConfig2D,
    StabilityLimits,
)
from cft_revival.pic2d.see import SEEConfig
from cft_revival.pic2d.simulation import (
    InjectionConfig,
    PIC2DConfig,
    SeedPlasmaConfig,
    Simulation,
)
from cft_revival.pic2d.sputtering import SputterConfig
from cft_revival.pic2d.warp_mixed_precision import MixedPrecisionConfig

try:
    import warp as wp
except ImportError:  # pragma: no cover
    wp = None  # type: ignore[assignment]


def _cuda_available() -> bool:
    if wp is None:
        return False
    try:
        wp.init()
        return bool(wp.is_cuda_available())
    except (RuntimeError, OSError):
        return False


pytestmark = pytest.mark.skipif(not _cuda_available(), reason="CUDA GPU required")


def _make_base_grid_and_field():
    geom = ChannelGeometry(
        bore_radius_m=1.5e-3,
        z_min_m=0.0,
        z_max_m=6.0e-3,
        cone_start_z_m=6.0e-3,
        exit_radius_m=1.5e-3,
    )
    grid = Grid2D(geom, radial_cells=16, axial_cells=48)
    # Oblique cusp-like magnetic field with B_r vanishing on axis (r = 0)
    r_frac = (grid.r_m / geom.bore_radius_m)[:, None]
    b_r = np.broadcast_to(0.06 * r_frac, grid.node_shape).copy()
    b_z = np.full(grid.node_shape, 0.08, dtype=np.float64)
    oblique = MagneticFieldMap(grid=grid, b_r_t=b_r, b_z_t=b_z, provenance={"source": "test-oblique"})
    return grid, oblique


def _ecsim_field_scheme() -> FieldSchemeConfig:
    return FieldSchemeConfig(
        gather="ec",
        semi_implicit_c=0.5,
        relax_explicit_stability_gates=True,
        ecsim_solver="mg",
        shape_order=2,
        pusher_mode="exact_angle",
    )


def _relaxed_limits() -> StabilityLimits:
    return StabilityLimits(
        max_omega_pe_dt=5.0,
        max_omega_ce_dt=5.0,
        max_cell_debye_ratio=50.0,
        max_particle_courant=2.5,
        max_collision_probability=0.9,
    )


def test_b1_local_ecdi_cuda_step_graph() -> None:
    """B1 local ECDI updates alpha(r, z) on GPU inside step_graph=True and scatters electrons."""
    grid, field = _make_base_grid_and_field()
    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=300.0, exit_v=0.0),
        dt_s=4.0e-12,
        macro_weight=5.0e5,
        seed=101,
        seed_plasma=SeedPlasmaConfig(density_per_m3=2.0e17, electron_temperature_ev=8.0, ion_temperature_ev=0.5),
        injection=InjectionConfig(electron_current_a=0.05, electron_temperature_ev=2.0),
        local_ecdi=LocalECDIConfig(enabled=True, c_ecdi=0.12, update_interval_steps=5, relaxation_factor=0.35),
        field_scheme=_ecsim_field_scheme(),
        poisson=PoissonConfig2D(method="device-direct", relative_tolerance=1e-7),
        limits=_relaxed_limits(),
        device_sync_steps=20,
        series_interval_steps=20,
        runtime_stability_check_steps=20,
        ion_subcycle=5,
    )
    sim = Simulation(cfg, field, backend="warp-cuda", step_graph=True, fast_atomic_append=True)
    sim.advance(60, accumulate_from_step=0)

    assert sim.backend.step_graph_active is True
    ecdi = sim.local_ecdi_summary()
    assert ecdi is not None
    assert np.isfinite(ecdi["alpha_mean"]) and np.isfinite(ecdi["alpha_max"])
    assert ecdi["alpha_min"] >= cfg.local_ecdi.alpha_min - 1e-12
    assert ecdi["alpha_max"] <= cfg.local_ecdi.alpha_max + 1e-12
    assert ecdi["alpha_max"] > cfg.local_ecdi.alpha_min
    st = sim.export_state()
    assert st.cumulative.get("anomalous", 0.0) > 0.0


@pytest.mark.parametrize("ion_see_yield", [0.0, 0.05])
def test_b2_sputtering_cuda_step_graph(ion_see_yield: float) -> None:
    """B2 sputtering tallies energetic ion wall impacts cleanly both with and without ion SEE."""
    grid, field = _make_base_grid_and_field()
    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=300.0, exit_v=0.0),
        dt_s=4.0e-12,
        macro_weight=5.0e5,
        seed=202,
        # Energetic ions so wall impacts exceed the 35 eV BN sputter threshold quickly
        seed_plasma=SeedPlasmaConfig(density_per_m3=2.0e17, electron_temperature_ev=10.0, ion_temperature_ev=180.0),
        see=SEEConfig(enabled=True, material="BN", ion_induced_yield=ion_see_yield),
        sputtering=SputterConfig(enabled=True, material="BN", wall_thickness_m=1.0e-3),
        field_scheme=_ecsim_field_scheme(),
        poisson=PoissonConfig2D(method="device-direct", relative_tolerance=1e-7),
        limits=_relaxed_limits(),
        device_sync_steps=20,
        series_interval_steps=20,
        runtime_stability_check_steps=20,
        ion_subcycle=2,
    )
    sim = Simulation(cfg, field, backend="warp-cuda", step_graph=True, fast_atomic_append=True)
    sim.advance(60, accumulate_from_step=0)

    assert sim.backend.step_graph_active is True
    erosion = sim.erosion_summary()
    assert erosion is not None
    assert erosion["material"] == "BN"
    assert erosion["total_sputter_impacts"] > 0.0
    assert erosion["total_eroded_vol_m3"] > 0.0
    assert erosion["peak_erosion_nm_s"] > 0.0
    assert erosion["peak_erosion_mm_khr"] > 0.0
    assert np.isfinite(erosion["lifetime_hr"]) and erosion["lifetime_hr"] > 0.0
    # Verify see_hit_i flags were properly cleared after every ion step (no lingering stale flags)
    assert int(np.sum(sim.backend.see_hit_i.numpy())) == 0


def test_b3_external_circuit_cuda_in_place_boundary() -> None:
    """B3 external RLC + keeper circuit dynamically updates anode Dirichlet boundary without recapturing graphs."""
    grid, field = _make_base_grid_and_field()
    ckt_cfg = ExternalCircuitConfig(
        enabled=True,
        supply_voltage_v=350.0,
        resistance_ohm=25.0,
        inductance_h=50.0e-6,
        capacitance_f=0.05e-6,
        cathode_keeper_drop_v=18.0,
        cathode_impedance_ohm=4.0,
    )
    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=350.0, exit_v=0.0),
        dt_s=4.0e-12,
        macro_weight=5.0e5,
        seed=303,
        seed_plasma=SeedPlasmaConfig(density_per_m3=2.0e17, electron_temperature_ev=10.0, ion_temperature_ev=0.5),
        injection=InjectionConfig(electron_current_a=0.10, electron_temperature_ev=2.0),
        external_circuit=ckt_cfg,
        field_scheme=_ecsim_field_scheme(),
        poisson=PoissonConfig2D(method="device-direct", relative_tolerance=1e-7),
        limits=_relaxed_limits(),
        device_sync_steps=20,
        series_interval_steps=20,
        runtime_stability_check_steps=20,
        ion_subcycle=5,
    )
    sim = Simulation(cfg, field, backend="warp-cuda", step_graph=True, fast_atomic_append=True)
    # Initial anode potential must already include the 18 V keeper drop (350 - 18 = 332 V)
    assert abs(sim.backend._current_anode_v - 332.0) < 1e-12

    sim.advance(40, accumulate_from_step=0)
    # Run another 60 steps; verify dynamic circuit updates work cleanly and in-place set_anode_potential
    # causes zero extra graph captures when particle capacity is unchanged.
    sim.advance(60, accumulate_from_step=40)
    ckt = sim.external_circuit_summary()
    assert ckt is not None
    assert ckt["steps"] == 5  # 100 steps / 20 device_sync_steps
    assert np.isfinite(ckt["v_anode_v"]) and np.isfinite(ckt["v_cap_v"]) and np.isfinite(ckt["i_supply_a"])

    # Verify in-place set_anode_potential does not invalidate captured step_graphs AND updates phi on anode
    captures_before = sim.backend.graph_captures
    sim.backend.set_anode_potential(275.0)
    sim.advance(1, accumulate_from_step=100)
    assert sim.backend.graph_captures == captures_before
    sim.backend.flush()
    phi = sim.backend.phi.numpy().reshape(grid.node_shape)
    anode_vals = phi[sim.masks.anode_node]
    assert np.allclose(anode_vals, 275.0, atol=1e-9)


def test_full_cft_stack_b1_b2_b3_with_ceramic_and_mixed_precision() -> None:
    """All-in CFT stack (ECsim-MG + TSC + FP32 fused push + Floating Al2O3 + B1 + B2 + B3) runs stably on CUDA."""
    geom = ChannelGeometry(
        bore_radius_m=1.5e-3,
        z_min_m=0.0,
        z_max_m=6.0e-3,
        cone_start_z_m=6.0e-3,
        exit_radius_m=1.5e-3,
        plume_radius_m=3.0e-3,
        plume_length_m=3.0e-3,
        body_dielectric_radius_m=2.25e-3,
    )
    grid = Grid2D(geom, radial_cells=24, axial_cells=72)
    r_frac = (grid.r_m / geom.max_radius_m)[:, None]
    b_r = np.broadcast_to(0.06 * r_frac, grid.node_shape).copy()
    b_z = np.full(grid.node_shape, 0.08, dtype=np.float64)
    field = MagneticFieldMap(grid=grid, b_r_t=b_r, b_z_t=b_z, provenance={"source": "test-plume"})
    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=400.0, exit_v=0.0),
        dt_s=6.0e-12,
        macro_weight=5.0e5,
        seed=404,
        seed_plasma=SeedPlasmaConfig(density_per_m3=2.0e17, electron_temperature_ev=10.0, ion_temperature_ev=120.0, region="channel"),
        injection=InjectionConfig(electron_current_a=0.08, electron_temperature_ev=2.0),
        see=SEEConfig(enabled=True, material="Al2O3", enforce_space_charge_limit=True),
        dielectric=DielectricWallConfig(enabled=True, relative_permittivity=9.8, backing_potential_v=0.0),
        field_scheme=_ecsim_field_scheme(),
        mixed_precision=MixedPrecisionConfig(enabled=True),
        local_ecdi=LocalECDIConfig(enabled=True, c_ecdi=0.08, update_interval_steps=10),
        sputtering=SputterConfig(enabled=True, material="Al2O3", wall_thickness_m=1.0e-3),
        external_circuit=ExternalCircuitConfig(
            enabled=True,
            supply_voltage_v=400.0,
            resistance_ohm=10.0,
            inductance_h=100.0e-6,
            capacitance_f=0.1e-6,
            cathode_keeper_drop_v=15.0,
            cathode_impedance_ohm=2.0,
        ),
        poisson=PoissonConfig2D(method="device-direct", relative_tolerance=1e-7),
        limits=_relaxed_limits(),
        device_sync_steps=20,
        series_interval_steps=20,
        runtime_stability_check_steps=20,
        ion_subcycle=5,
    )
    sim = Simulation(cfg, field, backend="warp-cuda", step_graph=True, fast_atomic_append=True)
    sim.advance(80, accumulate_from_step=0)

    assert sim.backend.step_graph_active is True
    assert sim.backend.prod_ecsim.polish_count == 0
    ecdi = sim.local_ecdi_summary()
    erosion = sim.erosion_summary()
    ckt = sim.external_circuit_summary()
    assert ecdi is not None and np.isfinite(ecdi["alpha_mean"])
    assert erosion is not None and erosion["material"] == "Al2O3" and erosion["total_sputter_impacts"] > 0.0
    assert ckt is not None and ckt["steps"] == 4 and ckt["v_anode_v"] < 400.0


def test_b1_b3_checkpoint_export_load_parity() -> None:
    """Exporting and reloading B1–B3 state preserves ECDI alpha, sputter totals, and RLC state to machine precision."""
    grid, field = _make_base_grid_and_field()
    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=360.0, exit_v=0.0),
        dt_s=4.0e-12,
        macro_weight=5.0e5,
        seed=505,
        seed_plasma=SeedPlasmaConfig(density_per_m3=2.0e17, electron_temperature_ev=10.0, ion_temperature_ev=180.0),
        injection=InjectionConfig(electron_current_a=0.08, electron_temperature_ev=2.0),
        local_ecdi=LocalECDIConfig(enabled=True, c_ecdi=0.15, update_interval_steps=5),
        sputtering=SputterConfig(enabled=True, material="BN", wall_thickness_m=1.0e-3),
        external_circuit=ExternalCircuitConfig(
            enabled=True,
            supply_voltage_v=360.0,
            resistance_ohm=15.0,
            inductance_h=80.0e-6,
            capacitance_f=0.08e-6,
            cathode_keeper_drop_v=14.0,
            cathode_impedance_ohm=3.0,
        ),
        field_scheme=_ecsim_field_scheme(),
        poisson=PoissonConfig2D(method="device-direct", relative_tolerance=1e-7),
        limits=_relaxed_limits(),
        device_sync_steps=20,
        series_interval_steps=20,
        runtime_stability_check_steps=20,
        ion_subcycle=2,
    )
    sim1 = Simulation(cfg, field, backend="warp-cuda", step_graph=True, fast_atomic_append=True)
    sim1.advance(40, accumulate_from_step=0)
    st1 = sim1.export_state()
    aux1 = sim1.export_b1_b3_state()
    ecdi1 = sim1.local_ecdi_summary()
    er1 = sim1.erosion_summary()
    ckt1 = sim1.external_circuit_summary()
    assert ecdi1 is not None and er1 is not None and ckt1 is not None
    assert er1["total_eroded_vol_m3"] > 0.0

    # Restore into a fresh Simulation instance and verify exact machine-precision state parity
    sim2 = Simulation(cfg, field, backend="warp-cuda", step_graph=True, fast_atomic_append=True)
    sim2.load_state(st1)
    sim2.load_b1_b3_state(aux1)
    ecdi2 = sim2.local_ecdi_summary()
    er2 = sim2.erosion_summary()
    ckt2 = sim2.external_circuit_summary()
    assert ecdi2 is not None and er2 is not None and ckt2 is not None
    assert np.isclose(ecdi2["alpha_mean"], ecdi1["alpha_mean"], rtol=1e-12, atol=1e-12)
    assert np.isclose(ecdi2["alpha_max"], ecdi1["alpha_max"], rtol=1e-12, atol=1e-12)
    assert np.isclose(er2["total_eroded_vol_m3"], er1["total_eroded_vol_m3"], rtol=1e-12, atol=1e-30)
    assert np.isclose(er2["peak_erosion_mm_khr"], er1["peak_erosion_mm_khr"], rtol=1e-12, atol=1e-12)
    assert np.isclose(ckt2["v_cap_v"], ckt1["v_cap_v"], rtol=1e-12, atol=1e-12)
    assert np.isclose(ckt2["i_supply_a"], ckt1["i_supply_a"], rtol=1e-12, atol=1e-12)
    assert np.isclose(ckt2["v_anode_v"], ckt1["v_anode_v"], rtol=1e-12, atol=1e-12)
    assert ckt2["steps"] == ckt1["steps"]
    # Advance resumed sim cleanly to verify CUDA graph capture and continuation work seamlessly
    sim2.advance(20, accumulate_from_step=40)
    assert sim2.external_circuit_summary()["steps"] == ckt1["steps"] + 1

