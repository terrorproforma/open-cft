"""Production CPU & Warp (CUDA) integration tests for Impact #6 (Conservative Variable-Weight Resampling)."""

from __future__ import annotations

import numpy as np
import pytest

from cft_revival.pic2d.fields import uniform_field_map
from cft_revival.pic2d.models import (
    BoundaryPotentials,
    ChannelGeometry,
    FieldSchemeConfig,
    Grid2D,
    ParticleArrays,
    PoissonConfig2D,
    StabilityLimits,
)
from cft_revival.pic2d.particle_resampling import ResamplingConfig
from cft_revival.pic2d.simulation import (
    PIC2DConfig,
    Simulation,
    SimulationState,
    empty_cumulative,
)
from cft_revival.pic2d.warp_backend import device_available

HAS_CUDA = device_available("cuda:0")


def _make_dense_sparse_setup(
    *,
    resampling: ResamplingConfig | None = None,
    resampling_interval_steps: int = 0,
    shape_order: int = 1,
) -> tuple[PIC2DConfig, SimulationState, object]:
    geom = ChannelGeometry(1.5e-3, 0.0, 4.0e-3, 4.0e-3, 1.5e-3)
    grid = Grid2D(geom, radial_cells=8, axial_cells=16)
    field = uniform_field_map(grid, 0.04)

    config = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=50.0, exit_v=0.0),
        dt_s=2.0e-12,
        macro_weight=1.0e5,
        reference_density_per_m3=1.0e17,
        reference_electron_temperature_ev=5.0,
        max_electron_energy_ev=100.0,
        poisson=PoissonConfig2D(method="device-direct"),
        limits=StabilityLimits(
            max_omega_pe_dt=0.5,
            max_omega_ce_dt=0.5,
            max_cell_debye_ratio=2.0,
            max_particle_courant=1.0,
        ),
        field_scheme=FieldSchemeConfig(
            gather="ec",
            shape_order=shape_order,  # type: ignore[arg-type]
            relax_explicit_stability_gates=True,
        ),
        resampling=resampling,
        resampling_interval_steps=resampling_interval_steps,
        seed=7,
        series_interval_steps=5,
        runtime_stability_check_steps=5,
        device_sync_steps=5,
    )

    rng = np.random.default_rng(999)
    # Dense core: 2000 particles packed into a few central cells -> triggers N-to-2 merging!
    n_dense = 2000
    r_dense = rng.uniform(0.2e-3, 0.6e-3, size=n_dense)
    z_dense = rng.uniform(1.5e-3, 2.2e-3, size=n_dense)
    # Sparse tail: 20 heavy particles in outer cells -> triggers 1-to-2 splitting!
    n_sparse = 20
    r_sparse = rng.uniform(0.9e-3, 1.2e-3, size=n_sparse)
    z_sparse = rng.uniform(2.8e-3, 3.3e-3, size=n_sparse)

    r_all = np.concatenate((r_dense, r_sparse))
    z_all = np.concatenate((z_dense, z_sparse))
    w_all = np.concatenate((np.ones(n_dense, dtype=np.float64), np.full(n_sparse, 8.0, dtype=np.float64)))
    v_th = 6.0e5
    vr = rng.normal(0.0, v_th, size=r_all.size)
    vt = rng.normal(0.0, v_th, size=r_all.size)
    vz = rng.normal(0.0, v_th, size=r_all.size)

    electrons = ParticleArrays(r_all, z_all, vr, vt, vz, weight_mult=w_all)
    ions = ParticleArrays(
        r_all.copy(), z_all.copy(),
        np.zeros_like(vr), np.zeros_like(vt), np.zeros_like(vz),
        weight_mult=w_all.copy(),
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
    return config, state, field


def test_resampling_legacy_identity_invariance() -> None:
    """When resampling is None/0, it is absent from to_dict() and config_sha256 is unchanged."""
    cfg_off, _, _ = _make_dense_sparse_setup(resampling=None, resampling_interval_steps=0)
    assert cfg_off.resampling_active is False
    assert "resampling" not in cfg_off.to_dict()

    cfg_on, _, _ = _make_dense_sparse_setup(
        resampling=ResamplingConfig(target_ppc_min=4, target_ppc_max=32, min_weight=0.5),
        resampling_interval_steps=5,
    )
    assert cfg_on.resampling_active is True
    assert "resampling" in cfg_on.to_dict()
    assert cfg_on.to_dict()["resampling_interval_steps"] == 5


@pytest.mark.parametrize("device", ["cpu", *(["cuda:0"] if HAS_CUDA else [])])
@pytest.mark.parametrize("shape_order", [1, 2])
def test_production_resampling_cpu_warp_parity_and_compression(device: str, shape_order: int) -> None:
    """Impact #6: Production GPU-resident resampling compresses dense cells, splits sparse cells,
    conserves total physical weight/charge, and matches CPUBackend to machine precision."""
    rcfg = ResamplingConfig(
        target_ppc_min=4,
        target_ppc_max=32,
        min_weight=0.5,
        max_weight_ratio=64.0,
        velocity_bins_per_axis=2,
    )
    config, init_state, field = _make_dense_sparse_setup(
        resampling=rcfg, resampling_interval_steps=5, shape_order=shape_order
    )
    init_e_weight = float(np.sum(init_state.electrons.weight_mult))
    init_i_weight = float(np.sum(init_state.ions.weight_mult))

    sim_cpu = Simulation(config, field, backend="cpu")
    sim_cpu.load_state(init_state.copy())
    sim_cpu.run(10)
    st_cpu = sim_cpu.export_state()

    sim_wp = Simulation(config, field, backend="warp", device=device, step_graph=(device != "cpu"))
    sim_wp.load_state(init_state.copy())
    sim_wp.run(10)
    st_wp = sim_wp.export_state()

    # Must have actually compressed the dense core!
    assert st_cpu.electrons.count < init_state.electrons.count // 2
    assert st_wp.electrons.count == st_cpu.electrons.count
    assert st_wp.ions.count == st_cpu.ions.count
    assert st_wp.cumulative["resampling_merged_in"] > 1000
    assert st_wp.cumulative["resampling_split_in"] > 0

    # Total physical weight conserved (all particles stayed inside the channel for 10 steps)
    assert st_wp.electrons.weight_mult is not None
    assert st_wp.ions.weight_mult is not None
    assert np.isclose(np.sum(st_wp.electrons.weight_mult), init_e_weight, rtol=1e-12)
    assert np.isclose(np.sum(st_wp.ions.weight_mult), init_i_weight, rtol=1e-12)

    # Field potential & total energy agree between CPU and Warp CUDA!
    assert np.allclose(st_wp.phi_v, st_cpu.phi_v, rtol=1e-9, atol=1e-8)
    s_cpu = sim_cpu.backend.series_sample()
    s_wp = sim_wp.backend.series_sample()
    assert np.isclose(s_wp["kinetic_electron_j"], s_cpu["kinetic_electron_j"], rtol=1e-9)
    assert np.isclose(s_wp["momentum_z_electrons"], s_cpu["momentum_z_electrons"], rtol=1e-8, atol=1e-22)
