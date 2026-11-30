"""Production CPU & Warp (CUDA) integration tests for Impact #4 (TSC) and Impact #5 (Magnetized Pusher)."""

from __future__ import annotations

import numpy as np
import pytest

from cft_revival.pic2d.fields import MagneticFieldMap
from cft_revival.pic2d.models import (
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    BoundaryPotentials,
    ChannelGeometry,
    FieldSchemeConfig,
    Grid2D,
    ParticleArrays,
    PoissonConfig2D,
    StabilityLimits,
)
from cft_revival.pic2d.simulation import (
    PIC2DConfig,
    Simulation,
    SimulationState,
    empty_cumulative,
)
from cft_revival.pic2d.warp_backend import device_available

HAS_CUDA = device_available("cuda:0")


def _make_channel_setup(
    *,
    b_peak_t: float = 0.08,
    dt_s: float = 2.0e-12,
    field_scheme: FieldSchemeConfig | None = None,
    poisson_method: str = "direct",
) -> tuple[PIC2DConfig, MagneticFieldMap, SimulationState]:
    geom = ChannelGeometry(1.5e-3, 0.0, 4.0e-3, 4.0e-3, 1.5e-3)
    grid = Grid2D(geom, radial_cells=16, axial_cells=32)
    z = grid.z_m[None, :]
    r = grid.r_m[:, None]
    # Axisymmetric magnetic cusp / mirror (strong gradient along z)
    z_mid = 0.5 * geom.channel_length_m
    b_z = b_peak_t * (0.25 + 0.75 * ((z - z_mid) / z_mid) ** 2) * np.ones_like(r)
    b_r = -0.5 * r * b_peak_t * (1.5 * (z - z_mid) / (z_mid**2))
    field = MagneticFieldMap(grid, b_r, b_z, "synthetic-cusp-test")

    config = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=200.0, exit_v=0.0),
        dt_s=dt_s,
        macro_weight=1.0e5,
        reference_density_per_m3=1.0e17,
        reference_electron_temperature_ev=10.0,
        max_electron_energy_ev=250.0,
        poisson=PoissonConfig2D(method=poisson_method),  # type: ignore[arg-type]
        limits=StabilityLimits(
            max_omega_pe_dt=0.5,
            max_omega_ce_dt=0.2,
            max_cell_debye_ratio=2.0,
            max_particle_courant=1.0,
        ),
        field_scheme=field_scheme,
        seed=42,
        series_interval_steps=10,
        runtime_stability_check_steps=10,
        device_sync_steps=5,
    )

    rng = np.random.default_rng(12345)
    n_p = 512
    r_p = geom.exit_radius_m * 0.75 * np.sqrt(rng.uniform(0.05, 0.95, size=n_p))
    z_p = rng.uniform(0.15 * geom.channel_length_m, 0.85 * geom.channel_length_m, size=n_p)
    v_th = 1.5e6
    vr = rng.normal(0.0, v_th, size=n_p)
    vt = rng.normal(0.0, v_th, size=n_p)
    vz = rng.normal(0.0, v_th, size=n_p)
    electrons = ParticleArrays(r_p, z_p, vr, vt, vz)
    ions = ParticleArrays(
        r_p.copy(), z_p.copy(),
        np.zeros(n_p), np.zeros(n_p), np.zeros(n_p),
    )
    shape = grid.node_shape
    state = SimulationState(
        step=0,
        time_s=0.0,
        electrons=electrons,
        ions=ions,
        surface_charge_c=np.zeros(shape, dtype=np.float64),
        phi_v=np.zeros(shape, dtype=np.float64),
        injection_carry=0.0,
        cumulative=empty_cumulative(),
    )
    return config, field, state


def test_field_scheme_legacy_identity_invariance() -> None:
    """Default shape_order=1 and pusher_mode='boris' must keep to_dict() and config_sha256 unchanged."""
    fs_default = FieldSchemeConfig(gather="ec", semi_implicit_c=0.5)
    assert fs_default.to_dict() == {"gather": "ec", "semi_implicit_c": 0.5}
    assert "shape_order" not in fs_default.to_dict()
    assert "pusher_mode" not in fs_default.to_dict()

    fs_tsc = FieldSchemeConfig(gather="ec", shape_order=2)
    assert fs_tsc.active is True
    assert fs_tsc.to_dict()["shape_order"] == 2

    fs_sub = FieldSchemeConfig(pusher_mode="subcycled", max_sub_omega_ce_dt=0.15, max_substeps=12)
    assert fs_sub.active is True
    d_sub = fs_sub.to_dict()
    assert d_sub["pusher_mode"] == "subcycled"
    assert d_sub["max_sub_omega_ce_dt"] == 0.15
    assert d_sub["max_substeps"] == 12


@pytest.mark.parametrize("device", ["cpu", *(["cuda:0"] if HAS_CUDA else [])])
def test_production_tsc_cpu_warp_parity(device: str) -> None:
    """Impact #4: Production TSC (shape_order=2) in WarpBackend matches CPUBackend to roundoff."""
    fs = FieldSchemeConfig(gather="ec", shape_order=2, relax_explicit_stability_gates=True)
    config, field, init_state = _make_channel_setup(
        b_peak_t=0.04, dt_s=2.0e-12, field_scheme=fs, poisson_method="device-direct"
    )
    sim_cpu = Simulation(config, field, backend="cpu")
    sim_cpu.load_state(init_state.copy())
    sim_cpu.run(10)
    st_cpu = sim_cpu.export_state()

    sim_wp = Simulation(config, field, backend="warp", device=device, step_graph=(device != "cpu"))
    sim_wp.load_state(init_state.copy())
    sim_wp.run(10)
    st_wp = sim_wp.export_state()

    assert st_wp.electrons.count == st_cpu.electrons.count
    assert st_wp.ions.count == st_cpu.ions.count
    assert np.allclose(st_wp.phi_v, st_cpu.phi_v, rtol=1e-10, atol=1e-9)
    assert np.allclose(st_wp.electrons.r_m, st_cpu.electrons.r_m, rtol=1e-10, atol=1e-12)
    assert np.allclose(st_wp.electrons.z_m, st_cpu.electrons.z_m, rtol=1e-10, atol=1e-12)
    assert np.allclose(st_wp.electrons.vr_m_per_s, st_cpu.electrons.vr_m_per_s, rtol=1e-9, atol=1e-4)
    assert np.allclose(st_wp.electrons.vz_m_per_s, st_cpu.electrons.vz_m_per_s, rtol=1e-9, atol=1e-4)


@pytest.mark.parametrize("pusher_mode", ["exact_angle", "subcycled"])
@pytest.mark.parametrize("device", ["cpu", *(["cuda:0"] if HAS_CUDA else [])])
def test_production_magnetized_pusher_high_omega_ce_dt_parity(pusher_mode: str, device: str) -> None:
    """Impact #5: Exact-angle & subcycled pushers admit omega_ce*dt > 1.0 and match CPU to roundoff."""
    # B_peak = 0.7 T, dt = 12 ps -> omega_ce * dt = 1.48 >> 0.2!
    fs = FieldSchemeConfig(
        gather="ec",
        pusher_mode=pusher_mode,  # type: ignore[arg-type]
        max_sub_omega_ce_dt=0.2,
        max_substeps=16,
        relax_explicit_stability_gates=True,
    )
    config, field, init_state = _make_channel_setup(
        b_peak_t=0.7, dt_s=9.0e-12, field_scheme=fs, poisson_method="device-direct"
    )
    omega_ce_dt = ELEMENTARY_CHARGE_C * field.max_b_t * config.dt_s / ELECTRON_MASS_KG
    assert omega_ce_dt > 1.2

    sim_cpu = Simulation(config, field, backend="cpu")
    sim_cpu.load_state(init_state.copy())
    sim_cpu.run(10)
    st_cpu = sim_cpu.export_state()

    sim_wp = Simulation(config, field, backend="warp", device=device, step_graph=(device != "cpu"))
    sim_wp.load_state(init_state.copy())
    sim_wp.run(10)
    st_wp = sim_wp.export_state()

    assert st_wp.electrons.count == st_cpu.electrons.count
    assert np.allclose(st_wp.phi_v, st_cpu.phi_v, rtol=1e-10, atol=1e-9)
    assert np.allclose(st_wp.electrons.r_m, st_cpu.electrons.r_m, rtol=1e-10, atol=1e-12)
    assert np.allclose(st_wp.electrons.z_m, st_cpu.electrons.z_m, rtol=1e-10, atol=1e-12)
    assert np.allclose(st_wp.electrons.vr_m_per_s, st_cpu.electrons.vr_m_per_s, rtol=1e-9, atol=1e-4)
    assert np.allclose(st_wp.electrons.vt_m_per_s, st_cpu.electrons.vt_m_per_s, rtol=1e-9, atol=1e-4)
    assert np.allclose(st_wp.electrons.vz_m_per_s, st_cpu.electrons.vz_m_per_s, rtol=1e-9, atol=1e-4)


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA device unavailable")
def test_production_ecsim_mg_plus_tsc_plus_subcycled_cuda() -> None:
    """Combined #2 (ECsim-MG) + #4 (TSC) + #5 (Subcycled) runs cleanly end-to-end on CUDA."""
    fs = FieldSchemeConfig(
        gather="ec",
        semi_implicit_c=0.5,
        ecsim_solver="mg",
        shape_order=2,
        pusher_mode="subcycled",
        max_sub_omega_ce_dt=0.2,
        max_substeps=16,
        relax_explicit_stability_gates=True,
    )
    config, field, init_state = _make_channel_setup(
        b_peak_t=0.7, dt_s=9.0e-12, field_scheme=fs, poisson_method="pcg"
    )
    sim_wp = Simulation(config, field, backend="warp", device="cuda:0")
    sim_wp.load_state(init_state.copy())
    sim_wp.run(15)
    st_wp = sim_wp.export_state()
    assert st_wp.step == 15
    assert np.isfinite(st_wp.phi_v).all()
    assert st_wp.electrons.count > 0
