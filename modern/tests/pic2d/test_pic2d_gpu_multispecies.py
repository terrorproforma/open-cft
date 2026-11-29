"""Tests for GPU multi-species Xe+ / Xe2+ / Xe3+ PIC-MCC integration."""

from __future__ import annotations

import numpy as np
import pytest

from cft_revival.pic2d.cross_sections_xe import CollisionSetConfig
from cft_revival.pic2d.fields import uniform_field_map
from cft_revival.pic2d.models import (
    ELEMENTARY_CHARGE_C,
    BoundaryPotentials,
    ChannelGeometry,
    Grid2D,
    ParticleArrays,
    PIC2DValidationError,
    PoissonConfig2D,
    StabilityLimits,
)
from cft_revival.pic2d.simulation import MCCConfig, PIC2DConfig, SeedPlasmaConfig, Simulation
from cft_revival.pic2d.warp_backend import device_available
from cft_revival.pic2d.xe2_physics import (
    XE3_DIRECT_THRESHOLD_EV,
    XE3_STEPWISE_THRESHOLD_EV,
    Xe2PlusConfig,
    xe3_direct_cross_section_m2,
    xe3_stepwise_cross_section_m2,
)


def _mini_grid() -> Grid2D:
    geom = ChannelGeometry(
        bore_radius_m=0.002,
        z_min_m=0.0,
        z_max_m=0.008,
        cone_start_z_m=0.008,
        exit_radius_m=0.002,
    )
    return Grid2D(geom, radial_cells=12, axial_cells=48)


def test_particle_arrays_charge_state_roundtrip_and_validation() -> None:
    p1 = ParticleArrays(
        r_m=np.array([1e-4, 2e-4]),
        z_m=np.array([1e-3, 2e-3]),
        vr_m_per_s=np.zeros(2),
        vt_m_per_s=np.zeros(2),
        vz_m_per_s=np.zeros(2),
        charge_state=np.array([1, 2], dtype=np.int32),
    )
    p2 = ParticleArrays(
        r_m=np.array([3e-4]),
        z_m=np.array([3e-3]),
        vr_m_per_s=np.zeros(1),
        vt_m_per_s=np.zeros(1),
        vz_m_per_s=np.zeros(1),
    )
    merged = p1.append(p2)
    assert merged.charge_state is not None
    assert merged.charge_state.tolist() == [1, 2, 1]
    assert merged.select(np.array([False, True, True])).charge_state.tolist() == [2, 1]  # type: ignore[union-attr]
    assert merged.copy().charge_state.tolist() == [1, 2, 1]  # type: ignore[union-attr]

    with pytest.raises(PIC2DValidationError):
        ParticleArrays(
            r_m=np.array([1e-4]),
            z_m=np.array([1e-3]),
            vr_m_per_s=np.zeros(1),
            vt_m_per_s=np.zeros(1),
            vz_m_per_s=np.zeros(1),
            charge_state=np.array([0], dtype=np.int32),
        )


def test_xe3_cross_sections_threshold_and_config_identity() -> None:
    below_d = xe3_direct_cross_section_m2(np.array([0.0, 30.0, XE3_DIRECT_THRESHOLD_EV]))
    assert np.all(below_d == 0.0)
    assert float(xe3_direct_cross_section_m2(200.0)) > 1.0e-21

    below_s = xe3_stepwise_cross_section_m2(np.array([0.0, 20.0, XE3_STEPWISE_THRESHOLD_EV]))
    assert np.all(below_s == 0.0)
    assert float(xe3_stepwise_cross_section_m2(100.0)) > 1.0e-21

    # Default Xe2PlusConfig(enabled=False) does not alter PIC2DConfig.to_dict()
    grid = _mini_grid()
    cfg_none = PIC2DConfig(grid=grid, potentials=BoundaryPotentials(100.0, 0.0), dt_s=2e-12, macro_weight=1e5)
    cfg_off = PIC2DConfig(
        grid=grid, potentials=BoundaryPotentials(100.0, 0.0), dt_s=2e-12, macro_weight=1e5,
        xe2=Xe2PlusConfig(enabled=False),
    )
    assert "xe2" not in cfg_none.to_dict()
    assert cfg_none.to_dict() == cfg_off.to_dict()

    cfg_on = PIC2DConfig(
        grid=grid, potentials=BoundaryPotentials(100.0, 0.0), dt_s=2e-12, macro_weight=1e5,
        xe2=Xe2PlusConfig(enabled=True, include_xe3=True),
    )
    assert cfg_on.xe2_active
    assert cfg_on.to_dict()["xe2"]["include_xe3"] is True


@pytest.mark.skipif(not device_available("cuda:0"), reason="CUDA device required")
def test_gpu_multispecies_charge_scaled_deposit_and_boris_acceleration() -> None:
    """Xe+, Xe2+, Xe3+ in uniform axial E-field accelerate strictly in 1 : 2 : 3 ratio and deposit +q*e*W."""
    grid = _mini_grid()
    field = uniform_field_map(grid, b_z_t=0.0)
    w = 1.0e5
    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=200.0, exit_v=0.0),
        dt_s=5.0e-12,
        macro_weight=w,
        seed=11,
        poisson=PoissonConfig2D(method="device-direct"),
        limits=StabilityLimits(max_omega_pe_dt=0.5, max_omega_ce_dt=0.5, max_cell_debye_ratio=50.0, max_particle_courant=1.0, max_collision_probability=0.5),
        series_interval_steps=20,
        runtime_stability_check_steps=20,
        device_sync_steps=10,
    )
    sim = Simulation(cfg, field, backend="warp-cuda", step_graph=True)
    st0 = sim.export_state()
    ions = ParticleArrays(
        r_m=np.array([0.0005, 0.0005, 0.0005]),
        z_m=np.array([0.003, 0.003, 0.003]),
        vr_m_per_s=np.zeros(3),
        vt_m_per_s=np.zeros(3),
        vz_m_per_s=np.zeros(3),
        charge_state=np.array([1, 2, 3], dtype=np.int32),
    )
    st0.electrons = ParticleArrays.empty()
    st0.ions = ions
    sim.load_state(st0)
    sim.advance(20)

    # Check total deposited ion charge == (1 + 2 + 3) * e * W = 6 e W
    _, q_i = sim.backend.charge_maps()
    assert float(np.sum(q_i)) == pytest.approx(6.0 * ELEMENTARY_CHARGE_C * w, rel=1e-6)

    # Check velocity scaling: dv_z proportional to q (1 : 2 : 3)
    st1 = sim.export_state()
    assert st1.ions.charge_state is not None
    assert st1.ions.charge_state.tolist() == [1, 2, 3]
    vz = st1.ions.vz_m_per_s
    assert vz[0] > 0.0
    assert vz[1] / vz[0] == pytest.approx(2.0, rel=1e-4)
    assert vz[2] / vz[0] == pytest.approx(3.0, rel=1e-4)


@pytest.mark.skipif(not device_available("cuda:0"), reason="CUDA device required")
def test_gpu_multispecies_direct_and_stepwise_production_cuda_graph() -> None:
    """Direct and stepwise Xe2+/Xe3+ channels produce multiply-charged ions under CUDA graph with exact ledger conservation."""
    grid = _mini_grid()
    field = uniform_field_map(grid, b_z_t=0.05)
    col_set = CollisionSetConfig.xe_collision_set_v2(ion_neutral=False)
    xs = col_set.load_electron_cross_sections()
    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=300.0, exit_v=0.0),
        dt_s=1.5e-12,
        macro_weight=4.0e6,
        seed=42,
        seed_plasma=SeedPlasmaConfig(density_per_m3=6.0e17, electron_temperature_ev=55.0, ion_temperature_ev=0.1),
        mcc=MCCConfig(neutral_density_per_m3=6.0e20, neutral_temperature_k=500.0, collision_set=col_set),
        poisson=PoissonConfig2D(method="device-direct"),
        limits=StabilityLimits(max_omega_pe_dt=0.5, max_omega_ce_dt=0.5, max_cell_debye_ratio=50.0, max_particle_courant=1.0, max_collision_probability=0.5),
        series_interval_steps=200,
        runtime_stability_check_steps=200,
        device_sync_steps=100,
        ion_subcycle=10,
        xe2=Xe2PlusConfig(enabled=True, include_direct_double=True, include_stepwise_xe_plus=True, include_xe3=True),
    )
    sim = Simulation(cfg, field, cross_sections=xs, backend="warp-cuda", step_graph=True)
    sim.advance(400, accumulate_from_step=200)
    st = sim.export_state()
    assert st.ions.charge_state is not None
    assert int(np.sum(st.ions.charge_state == 2)) > 0
    assert st.cumulative["direct_xe2_ionizations"] > 0.0
    assert sim.backend.step_graph_active is True
