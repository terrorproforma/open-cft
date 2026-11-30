"""Production Warp (CPU & CUDA) integration tests for Impact #3 (Mixed-Precision FP32 Fused Push-Deposit)
and the full All-6-Combined Stack (#1 + #2 + #3 + #4 + #5 + #6)."""

from __future__ import annotations

import numpy as np
import pytest

from cft_revival.pic2d.fields import MagneticFieldMap
from cft_revival.pic2d.models import (
    BoundaryPotentials,
    ChannelGeometry,
    DielectricWallConfig,
    FieldSchemeConfig,
    Grid2D,
    ParticleArrays,
    PoissonConfig2D,
    StabilityLimits,
)
from cft_revival.pic2d.particle_resampling import ResamplingConfig
from cft_revival.pic2d.simulation import (
    InjectionConfig,
    PIC2DConfig,
    Simulation,
    SimulationState,
    empty_cumulative,
)
from cft_revival.pic2d.warp_backend import WarpBackend, device_available
from cft_revival.pic2d.warp_mixed_precision import MixedPrecisionConfig

HAS_CUDA = device_available("cuda:0")


def _make_setup(
    *,
    b_peak_t: float = 0.06,
    dt_s: float = 2.0e-12,
    field_scheme: FieldSchemeConfig | None = None,
    mixed_precision: MixedPrecisionConfig | None = None,
    resampling: ResamplingConfig | None = None,
    resampling_interval_steps: int = 0,
    poisson_method: str = "device-direct",
    with_injection: bool = False,
) -> tuple[PIC2DConfig, MagneticFieldMap, SimulationState]:
    geom = ChannelGeometry(1.5e-3, 0.0, 4.0e-3, 2.5e-3, 2.0e-3)
    grid = Grid2D(geom, radial_cells=12, axial_cells=24)
    z = grid.z_m[None, :]
    r = grid.r_m[:, None]
    z_mid = 0.5 * geom.channel_length_m
    b_z = b_peak_t * (0.25 + 0.75 * ((z - z_mid) / z_mid) ** 2) * np.ones_like(r)
    b_r = -0.5 * r * b_peak_t * (1.5 * (z - z_mid) / (z_mid**2))
    field = MagneticFieldMap(grid, b_r, b_z, "synthetic-mp-test")

    config = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=120.0, exit_v=0.0),
        dt_s=dt_s,
        macro_weight=1.0e5,
        reference_density_per_m3=1.0e17,
        reference_electron_temperature_ev=10.0,
        max_electron_energy_ev=200.0,
        injection=InjectionConfig(electron_current_a=5.0e-3, electron_temperature_ev=2.0) if with_injection else None,
        poisson=PoissonConfig2D(method=poisson_method),  # type: ignore[arg-type]
        limits=StabilityLimits(
            max_omega_pe_dt=0.5,
            max_omega_ce_dt=0.2,
            max_cell_debye_ratio=2.0,
            max_particle_courant=1.0,
        ),
        dielectric=DielectricWallConfig(enabled=True, relative_permittivity=9.8),
        field_scheme=field_scheme,
        resampling=resampling,
        resampling_interval_steps=resampling_interval_steps,
        mixed_precision=mixed_precision,
        seed=17,
        series_interval_steps=10,
        runtime_stability_check_steps=10,
        device_sync_steps=5,
    )

    rng = np.random.default_rng(777)
    n_p = 1200
    r_p = rng.uniform(0.15e-3, 1.1e-3, size=n_p)
    z_p = rng.uniform(0.6e-3, 3.4e-3, size=n_p)
    v_th = 1.0e6
    vr = rng.normal(0.0, v_th, size=n_p)
    vt = rng.normal(0.0, v_th, size=n_p)
    vz = rng.normal(0.0, v_th, size=n_p)
    electrons = ParticleArrays(r_p, z_p, vr, vt, vz)
    ions = ParticleArrays(r_p.copy(), z_p.copy(), np.zeros(n_p), np.zeros(n_p), np.zeros(n_p))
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


def test_mixed_precision_legacy_identity_invariance() -> None:
    """When mixed_precision is None or enabled=False, to_dict() and config_sha256 are unchanged."""
    cfg_none, _, _ = _make_setup(mixed_precision=None)
    cfg_off, _, _ = _make_setup(mixed_precision=MixedPrecisionConfig(enabled=False))
    assert cfg_none.mixed_precision_active is False
    assert cfg_off.mixed_precision_active is False
    assert cfg_none.to_dict() == cfg_off.to_dict()
    assert "mixed_precision" not in cfg_none.to_dict()

    cfg_on, _, _ = _make_setup(mixed_precision=MixedPrecisionConfig(enabled=True))
    assert cfg_on.mixed_precision_active is True
    assert cfg_on.to_dict()["mixed_precision"]["enabled"] is True


@pytest.mark.parametrize("device", ["cpu", *(["cuda:0"] if HAS_CUDA else [])])
def test_production_mixed_precision_fused_matches_fp64(device: str) -> None:
    """Impact #3: Production FP32 fused push-deposit matches FP64 potential and trajectories tightly."""
    fs = FieldSchemeConfig(gather="ec", relax_explicit_stability_gates=True)
    cfg_64, field, init_state = _make_setup(
        b_peak_t=0.05, dt_s=2.0e-12, field_scheme=fs, mixed_precision=None, with_injection=True
    )
    cfg_32, _, _ = _make_setup(
        b_peak_t=0.05, dt_s=2.0e-12, field_scheme=fs, mixed_precision=MixedPrecisionConfig(enabled=True), with_injection=True
    )

    sim_64 = Simulation(cfg_64, field, backend="warp", device=device, step_graph=(device != "cpu"))
    sim_64.load_state(init_state.copy())
    sim_64.run(15)
    st_64 = sim_64.export_state()

    sim_32 = Simulation(cfg_32, field, backend="warp", device=device, step_graph=(device != "cpu"))
    sim_32.load_state(init_state.copy())
    sim_32.run(15)
    st_32 = sim_32.export_state()

    assert st_32.step == 15
    assert abs(st_32.electrons.count - st_64.electrons.count) <= 2
    assert np.allclose(st_32.phi_v, st_64.phi_v, rtol=1e-4, atol=5e-3)
    s64 = sim_64.backend.series_sample()
    s32 = sim_32.backend.series_sample()
    assert np.isclose(s32["kinetic_electron_j"], s64["kinetic_electron_j"], rtol=1e-3)


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA device unavailable")
def test_all_six_upgrades_combined_end_to_end_cuda() -> None:
    """ALL 6/6 General-PIC upgrades running simultaneously on RTX 5090 CUDA:
    #1 Fast Atomic Append + GPU Cell Sort
    #2 CUDA-graphed ECsim-MG (C=0.5, ecsim_solver='mg')
    #3 Mixed-Precision FP32 Fused Push-Deposit
    #4 2nd-Order Quadratic B-Spline (TSC)
    #5 Adaptive Sub-Cycled Magnetized Pusher (omega_ce*dt > 1.2)
    #6 Conservative Variable-Weight N-to-2 Merge & 1-to-2 Split
    """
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
    rcfg = ResamplingConfig(target_ppc_min=4, target_ppc_max=24, min_weight=0.5, max_weight_ratio=32.0)
    cfg, field, init_state = _make_setup(
        b_peak_t=0.7,
        dt_s=8.0e-12,
        field_scheme=fs,
        mixed_precision=MixedPrecisionConfig(enabled=True),
        resampling=rcfg,
        resampling_interval_steps=10,
        poisson_method="pcg",
        with_injection=True,
    )
    sim = Simulation(cfg, field, backend="warp", device="cuda:0")
    # Enable #1 Fast Atomic Append + GPU Cell Sort on the production WarpBackend
    backend = WarpBackend(
        cfg,
        sim.masks,
        field,
        None,
        device="cuda:0",
        fast_atomic_append=True,
        particle_sort_interval=5,
    )
    backend.load_state(init_state.copy())
    for k in range(20):
        backend.step(accumulate=(k >= 10))
    st = backend.export_state()
    assert st.step == 20
    assert np.isfinite(st.phi_v).all()
    assert st.electrons.count > 0
    assert st.electrons.weight_mult is not None
    assert st.cumulative.get("resampling_merged_in", 0.0) > 0
