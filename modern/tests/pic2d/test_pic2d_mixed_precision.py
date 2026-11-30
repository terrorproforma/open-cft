"""Verification tests for the mixed-precision FP32-particle / FP64-field + int64-deposit engine."""

from __future__ import annotations

import numpy as np
import pytest

from cft_revival.pic2d import kernels
from cft_revival.pic2d.fields import linear_psi_field_map, uniform_field_map
from cft_revival.pic2d.mesh import build_mesh_masks
from cft_revival.pic2d.models import (
    BoundaryPotentials,
    ChannelGeometry,
    FieldSchemeConfig,
    Grid2D,
    ParticleArrays,
    PIC2DValidationError,
    PoissonConfig2D,
    StabilityLimits,
    electron_species,
    xenon_ion_species,
)
from cft_revival.pic2d.poisson import Poisson2D
from cft_revival.pic2d.simulation import PIC2DConfig, SeedPlasmaConfig, Simulation
from cft_revival.pic2d.warp_mixed_precision import (
    FIXED_POINT_SCALE_FP32_INT,
    DeviceSpeciesFP32,
    MixedPrecisionConfig,
    MixedPrecisionPICRunner,
    advance_positions_fp32_cpu,
    boris_push_fp32_cpu,
    deposit_fixed_fp32_cpu,
    step_mixed_precision_cpu,
    wall_surface_deposit_fp32_cpu,
)

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

CFT_GEOMETRY = ChannelGeometry(2.0e-3, 0.0, 24.0e-3, 18.0e-3, 3.0e-3)


def _warp_cpu_available() -> bool:
    if wp is None:
        return False
    try:
        wp.init()
        wp.get_device("cpu")
    except (RuntimeError, ValueError):
        return False
    return True


def _warp_cuda_available() -> bool:
    if wp is None:
        return False
    return bool(wp.is_cuda_available())


def _sample_plasma_particles(masks, count: int, seed: int = 11) -> ParticleArrays:
    """Sample interior plasma particles uniformly inside plasma cells."""

    rng = np.random.default_rng(seed)
    grid = masks.grid
    geom = grid.geometry
    ci, cj = np.nonzero(masks.plasma_cell)
    picks = rng.integers(0, ci.size, size=count)
    r_m = (ci[picks] + rng.uniform(0.05, 0.95, size=count)) * grid.dr_m
    z_m = geom.z_min_m + (cj[picks] + rng.uniform(0.05, 0.95, size=count)) * grid.dz_m
    vr = rng.normal(0.0, 1.0e5, size=count)
    vt = rng.normal(0.0, 1.0e5, size=count)
    vz = rng.normal(0.0, 1.0e5, size=count)
    return ParticleArrays(r_m, z_m, vr, vt, vz)


def _collisionless_sim_config(
    grid: Grid2D,
    *,
    ec_gather: bool = True,
    ion_subcycle: int = 1,
    seed: int = 13,
) -> PIC2DConfig:
    field_scheme = FieldSchemeConfig(gather="ec") if ec_gather else None
    return PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(300.0, 0.0),
        dt_s=5.0e-12,
        macro_weight=2.0e6,
        seed=seed,
        seed_plasma=SeedPlasmaConfig(1.0e16, 5.0),
        poisson=PoissonConfig2D(method="direct", relative_tolerance=1.0e-10),
        reference_density_per_m3=1.0e16,
        reference_electron_temperature_ev=5.0,
        limits=StabilityLimits(max_cell_debye_ratio=4.0),
        series_interval_steps=20,
        ion_subcycle=ion_subcycle,
        field_scheme=field_scheme,
    )


# ---------------------------------------------------------------------- config & storage
def test_mixed_precision_config_validation_and_to_dict():
    default = MixedPrecisionConfig()
    assert default.enabled is False
    assert default.to_dict() == {
        "enabled": False,
        "position_fp32": True,
        "velocity_fp32": True,
        "field_view_fp32": True,
    }
    custom = MixedPrecisionConfig(
        enabled=True, position_fp32=True, velocity_fp32=False, field_view_fp32=True
    )
    assert custom.to_dict()["enabled"] is True
    assert custom.to_dict()["velocity_fp32"] is False
    with pytest.raises(PIC2DValidationError):
        MixedPrecisionConfig(enabled="yes")  # type: ignore[arg-type]


@pytest.mark.skipif(not _warp_cpu_available(), reason="Warp CPU device unavailable")
def test_device_species_fp32_upload_download_roundtrip():
    grid = Grid2D(CFT_GEOMETRY, 12, 48)
    masks = build_mesh_masks(grid)
    particles = _sample_plasma_particles(masks, 256, seed=1)
    q_states = np.array([1, 2, 3, 1] * 64, dtype=np.int32)
    multi = ParticleArrays(
        particles.r_m,
        particles.z_m,
        particles.vr_m_per_s,
        particles.vt_m_per_s,
        particles.vz_m_per_s,
        charge_state=q_states,
    )
    dev = wp.get_device("cpu")
    dev_sp = DeviceSpeciesFP32.from_particle_arrays(multi, dev, capacity=512)
    assert dev_sp.capacity == 512
    assert dev_sp.bound == 256 and dev_sp.alive == 256
    assert dev_sp.memory_bytes() == 512 * 28
    assert dev_sp.r.dtype == wp.float32
    assert dev_sp.alive_flags.dtype == wp.int32
    assert dev_sp.charge_state.dtype == wp.int32

    restored = dev_sp.download()
    assert restored.count == 256
    assert restored.charge_state is not None
    assert np.array_equal(restored.charge_state, q_states)
    for attr in ("r_m", "z_m", "vr_m_per_s", "vt_m_per_s", "vz_m_per_s"):
        src = getattr(multi, attr)
        dst = getattr(restored, attr)
        assert np.array_equal(dst, src.astype(np.float32).astype(np.float64)), attr

    # Kill every even slot and verify compacted download drops dead particles cleanly.
    flags = np.ones(512, dtype=np.int32)
    flags[:256:2] = 0
    flags[256:] = 0
    wp.copy(dev_sp.alive_flags, wp.array(flags, dtype=wp.int32, device=dev))
    alive_only = dev_sp.download(compact=True)
    assert alive_only.count == 128
    assert alive_only.charge_state is not None
    assert np.array_equal(alive_only.charge_state, q_states[1::2])

    # Empty upload / download round-trip
    dev_sp.upload(ParticleArrays.empty())
    assert dev_sp.bound == 0 and dev_sp.alive == 0
    empty_out = dev_sp.download()
    assert empty_out.count == 0 and empty_out.charge_state is None


# ---------------------------------------------------------------------- exact charge conservation
def test_exact_discrete_charge_conservation_cpu():
    grid = Grid2D(CFT_GEOMETRY, 12, 96)
    masks = build_mesh_masks(grid)
    spec_e = electron_species(2.0e6)
    spec_i = xenon_ion_species(2.0e6)

    particles = _sample_plasma_particles(masks, 25_000, seed=42)
    # Include exact boundary edge coordinates to stress-test clamping & zero-remainder corners
    r_edge = np.array([0.0, grid.geometry.bore_radius_m, 1.0e-12, grid.dr_m, 0.5 * grid.dr_m])
    z_edge = np.array([
        grid.geometry.z_min_m,
        grid.geometry.z_max_m,
        grid.geometry.z_min_m + 1.0e-12,
        grid.geometry.z_min_m + grid.dz_m,
        0.5 * (grid.geometry.z_min_m + grid.geometry.z_max_m),
    ])
    zeros5 = np.zeros(5, dtype=np.float64)
    all_e = particles.append(ParticleArrays(r_edge, z_edge, zeros5, zeros5, zeros5))

    q_dep, acc = deposit_fixed_fp32_cpu(masks, spec_e, all_e, return_int64=True)
    expected_q = all_e.count * spec_e.charge_c * spec_e.macro_weight
    assert np.all(acc >= 0)
    assert int(acc.sum()) == all_e.count * FIXED_POINT_SCALE_FP32_INT
    rel_err = abs(float(q_dep.sum()) - expected_q) / abs(expected_q)
    assert rel_err < 1.0e-12

    # Order independence: reversed particle order produces bitwise-identical node charge map
    rev = ParticleArrays(
        all_e.r_m[::-1], all_e.z_m[::-1], all_e.vr_m_per_s[::-1], all_e.vt_m_per_s[::-1], all_e.vz_m_per_s[::-1]
    )
    q_rev = deposit_fixed_fp32_cpu(masks, spec_e, rev)
    assert np.array_equal(q_dep, q_rev)

    # Multi-charge ions (Xe+, Xe2+, Xe3+) conserve sum(Z_p) * q * W exactly
    rng = np.random.default_rng(99)
    q_states = rng.integers(1, 4, size=all_e.count, dtype=np.int32)
    ions_multi = ParticleArrays(
        all_e.r_m, all_e.z_m, all_e.vr_m_per_s, all_e.vt_m_per_s, all_e.vz_m_per_s, charge_state=q_states
    )
    q_i_dep, acc_i = deposit_fixed_fp32_cpu(masks, spec_i, ions_multi, return_int64=True)
    expected_qi = int(q_states.sum()) * spec_i.charge_c * spec_i.macro_weight
    assert int(acc_i.sum()) == int(q_states.sum()) * FIXED_POINT_SCALE_FP32_INT
    assert abs(float(q_i_dep.sum()) - expected_qi) / abs(expected_qi) < 1.0e-12


@pytest.mark.skipif(not _warp_cpu_available(), reason="Warp CPU device unavailable")
def test_exact_discrete_charge_conservation_warp_cpu():
    grid = Grid2D(CFT_GEOMETRY, 12, 96)
    masks = build_mesh_masks(grid)
    field = uniform_field_map(grid, 0.05)
    runner = MixedPrecisionPICRunner(
        masks, field, BoundaryPotentials(300.0, 0.0), dt_s=5.0e-12, macro_weight=2.0e6, device="cpu"
    )
    electrons = _sample_plasma_particles(masks, 10_000, seed=7)
    q_states = np.array([1, 2, 1, 3] * 2500, dtype=np.int32)
    ions = ParticleArrays(
        electrons.r_m,
        electrons.z_m,
        electrons.vr_m_per_s,
        electrons.vt_m_per_s,
        electrons.vz_m_per_s,
        charge_state=q_states,
    )
    runner.load_particles(electrons, ions)

    q_e_warp = runner.deposit("e")
    q_i_warp = runner.deposit("i")
    q_e_cpu = deposit_fixed_fp32_cpu(masks, runner.electron, electrons)
    q_i_cpu = deposit_fixed_fp32_cpu(masks, runner.ion, ions)

    assert np.array_equal(q_e_warp, q_e_cpu)
    assert np.array_equal(q_i_warp, q_i_cpu)
    expected_e = electrons.count * runner.electron.charge_c * runner.macro_weight
    expected_i = int(q_states.sum()) * runner.ion.charge_c * runner.macro_weight
    assert abs(float(q_e_warp.sum()) - expected_e) / abs(expected_e) < 1.0e-12
    assert abs(float(q_i_warp.sum()) - expected_i) / abs(expected_i) < 1.0e-12


def test_wall_surface_deposit_fp32_exact_conservation():
    grid = Grid2D(CFT_GEOMETRY, 12, 48)
    masks = build_mesh_masks(grid)
    rng = np.random.default_rng(17)
    n = 1000
    r_hit = np.full(n, grid.geometry.bore_radius_m + 0.1 * grid.dr_m)
    z_hit = rng.uniform(grid.geometry.z_min_m + 0.5 * grid.dz_m, grid.geometry.cone_start_z_m - 0.5 * grid.dz_m, size=n)
    signs = np.where(np.arange(n) % 3 == 0, 2, -1).astype(np.int64)
    quantum = runner_quantum = 1.602176634e-19 * 1.0e6
    surf = wall_surface_deposit_fp32_cpu(masks, r_hit, z_hit, signs, quantum)
    expected = float(signs.sum()) * runner_quantum
    assert abs(float(surf.sum()) - expected) / abs(expected) < 1.0e-12
    # Must never deposit on non-plasma nodes
    assert np.all(surf[~masks.plasma_node] == 0.0)


# ---------------------------------------------------------------------- single-particle accuracy
@pytest.mark.parametrize(
    "label,v0",
    [
        ("thermal_5eV", (1.0e6, 0.5e6, 0.8e6)),
        ("energetic_50eV", (3.0e6, -2.5e6, 1.5e6)),
        ("relativistic_0.7c", (1.2e8, 0.9e8, 1.4e8)),
    ],
)
def test_single_particle_gyro_orbit_fp32_vs_fp64(label: str, v0: tuple[float, float, float]):
    spec = electron_species(1.0)
    dt = 5.0e-12
    bx, bz = 0.01, 0.05
    r64, z64 = np.array([1.0e-3]), np.array([10.0e-3])
    vr64, vt64, vz64 = np.array([v0[0]]), np.array([v0[1]]), np.array([v0[2]])

    r32, z32 = r64.astype(np.float32), z64.astype(np.float32)
    vr32, vt32, vz32 = vr64.astype(np.float32), vt64.astype(np.float32), vz64.astype(np.float32)
    e0 = kernels.kinetic_energy_j(
        spec, ParticleArrays(r32.astype(np.float64), z32.astype(np.float64), vr32.astype(np.float64), vt32.astype(np.float64), vz32.astype(np.float64))
    )

    ex0, ez0 = np.array([0.0]), np.array([0.0])
    bx_arr, bz_arr = np.array([bx]), np.array([bz])
    for _ in range(100):
        vx64, vy64, vz64 = kernels.boris_push(vr64, vt64, vz64, ex0, ez0, bx_arr, bz_arr, spec.charge_c, spec.mass_kg, dt)
        r64, z64, vr64, vt64, _, _ = kernels.advance_positions(r64, z64, vx64, vy64, vz64, dt)

        vx32, vy32, vz32_out = boris_push_fp32_cpu(vr32, vt32, vz32, ex0, ez0, bx_arr, bz_arr, spec.charge_c, spec.mass_kg, dt)
        r32, z32, vr32, vt32, vz32 = advance_positions_fp32_cpu(r32, z32, vx32, vy32, vz32_out, dt)

    e1 = kernels.kinetic_energy_j(
        spec, ParticleArrays(r32.astype(np.float64), z32.astype(np.float64), vr32.astype(np.float64), vt32.astype(np.float64), vz32.astype(np.float64))
    )
    rel_r = abs(float(r32[0]) - float(r64[0])) / float(r64[0])
    rel_z = abs(float(z32[0]) - float(z64[0])) / float(z64[0])
    v_ref = np.array([vr64[0], vt64[0], vz64[0]])
    v_mp = np.array([float(vr32[0]), float(vt32[0]), float(vz32[0])])
    rel_v = float(np.linalg.norm(v_mp - v_ref) / np.linalg.norm(v_ref))
    rel_e = abs(e1 - e0) / e0

    assert rel_r < 1.0e-5, f"{label} rel_r={rel_r}"
    assert rel_z < 1.0e-5, f"{label} rel_z={rel_z}"
    assert rel_v < 1.0e-5, f"{label} rel_v={rel_v}"
    assert rel_e < 1.0e-5, f"{label} rel_e={rel_e}"


def test_single_particle_axial_acceleration_fp32_vs_fp64():
    dt = 5.0e-12
    ex_val, ez_val = 2.0e3, -1.25e4  # 300 V / 24 mm axial field
    bx_val, bz_val = 0.005, 0.04
    for spec, v0 in (
        (electron_species(1.0), (5.0e5, 3.0e5, 2.0e5)),
        (xenon_ion_species(1.0), (1.0e3, -5.0e2, 4.0e3)),
    ):
        r64, z64 = np.array([0.8e-3]), np.array([12.0e-3])
        vr64, vt64, vz64 = np.array([v0[0]]), np.array([v0[1]]), np.array([v0[2]])
        r32, z32 = r64.astype(np.float32), z64.astype(np.float32)
        vr32, vt32, vz32 = vr64.astype(np.float32), vt64.astype(np.float32), vz64.astype(np.float32)
        ex_a, ez_a = np.array([ex_val]), np.array([ez_val])
        bx_a, bz_a = np.array([bx_val]), np.array([bz_val])

        for _ in range(100):
            vx64, vy64, vz64 = kernels.boris_push(
                vr64, vt64, vz64, ex_a, ez_a, bx_a, bz_a, spec.charge_c, spec.mass_kg, dt
            )
            r64, z64, vr64, vt64, _, _ = kernels.advance_positions(r64, z64, vx64, vy64, vz64, dt)
            vx32, vy32, vz32_out = boris_push_fp32_cpu(
                vr32, vt32, vz32, ex_a, ez_a, bx_a, bz_a, spec.charge_c, spec.mass_kg, dt
            )
            r32, z32, vr32, vt32, vz32 = advance_positions_fp32_cpu(r32, z32, vx32, vy32, vz32_out, dt)

        rel_r = abs(float(r32[0]) - float(r64[0])) / float(r64[0])
        rel_z = abs(float(z32[0]) - float(z64[0])) / float(z64[0])
        v_ref = np.array([vr64[0], vt64[0], vz64[0]])
        v_mp = np.array([float(vr32[0]), float(vt32[0]), float(vz32[0])])
        rel_v = float(np.linalg.norm(v_mp - v_ref) / np.linalg.norm(v_ref))
        assert rel_r < 1.0e-5, (spec.name, rel_r)
        assert rel_z < 1.0e-5, (spec.name, rel_z)
        assert rel_v < 1.0e-5, (spec.name, rel_v)


@pytest.mark.skipif(not _warp_cpu_available(), reason="Warp CPU device unavailable")
@pytest.mark.parametrize("ec_gather", [True, False])
def test_warp_cpu_single_particle_gyro_and_accel_matches_fp64(ec_gather: bool):
    # Straight bore gives a uniform linear axial potential phi(z) = V0 * (1 - z/L)
    geom = ChannelGeometry(2.0e-3, 0.0, 24.0e-3, 24.0e-3, 2.0e-3)
    grid = Grid2D(geom, 8, 48)
    masks = build_mesh_masks(grid)
    field = uniform_field_map(grid, 0.04)
    dt = 5.0e-12
    potentials = BoundaryPotentials(240.0, 0.0)
    # Tiny macro_weight so space charge is negligible compared to applied 10 kV/m axial field
    runner = MixedPrecisionPICRunner(
        masks, field, potentials, dt_s=dt, macro_weight=1.0,
        device="cpu", ec_gather=ec_gather, fused_push_deposit=True,
    )
    e_init = ParticleArrays(
        np.array([1.0e-3]), np.array([12.0e-3]), np.array([8.0e5]), np.array([4.0e5]), np.array([3.0e5])
    )
    runner.load_particles(e_init, ParticleArrays.empty())
    runner.run(100, compact=True)
    e_warp, _ = runner.download_particles()
    assert e_warp.count == 1

    # Exact FP64 single-particle reference in E_z = +10 kV/m, B_z = 0.04 T
    spec = electron_species(1.0)
    r64, z64 = e_init.r_m.copy(), e_init.z_m.copy()
    vr64, vt64, vz64 = e_init.vr_m_per_s.copy(), e_init.vt_m_per_s.copy(), e_init.vz_m_per_s.copy()
    ez_applied = np.array([(potentials.anode_v - potentials.exit_v) / geom.length_m])
    ex_zero = np.array([0.0])
    bx_zero = np.array([0.0])
    bz_const = np.array([0.04])
    for _ in range(100):
        vx, vy, vz64 = kernels.boris_push(vr64, vt64, vz64, ex_zero, ez_applied, bx_zero, bz_const, spec.charge_c, spec.mass_kg, dt)
        r64, z64, vr64, vt64, _, _ = kernels.advance_positions(r64, z64, vx, vy, vz64, dt)

    rel_r = abs(float(e_warp.r_m[0]) - float(r64[0])) / float(r64[0])
    rel_z = abs(float(e_warp.z_m[0]) - float(z64[0])) / float(z64[0])
    v_ref = np.array([vr64[0], vt64[0], vz64[0]])
    v_warp = np.array([e_warp.vr_m_per_s[0], e_warp.vt_m_per_s[0], e_warp.vz_m_per_s[0]])
    rel_v = float(np.linalg.norm(v_warp - v_ref) / np.linalg.norm(v_ref))
    assert rel_r < 1.0e-5, rel_r
    assert rel_z < 1.0e-5, rel_z
    assert rel_v < 1.0e-5, rel_v


# ---------------------------------------------------------------------- multi-particle plasma evolution
@pytest.mark.parametrize("ec_gather", [True, False])
def test_multi_particle_plasma_evolution_cpu_mp_vs_fp64_simulation(ec_gather: bool):
    grid = Grid2D(CFT_GEOMETRY, 12, 96)
    field = linear_psi_field_map(grid, 2.0)
    config = _collisionless_sim_config(grid, ec_gather=ec_gather, ion_subcycle=1, seed=13)
    sim_fp64 = Simulation(config, field, backend="cpu")
    init_state = sim_fp64.state

    masks = sim_fp64.masks
    poisson = Poisson2D(masks, config.poisson)
    e_spec = sim_fp64.backend.electron
    i_spec = sim_fp64.backend.ion

    electrons = init_state.electrons.copy()
    ions = init_state.ions.copy()
    surface = init_state.surface_charge_c.copy()
    phi_mp = init_state.phi_v.copy()
    steps = 40
    for _ in range(steps):
        res = step_mixed_precision_cpu(
            masks,
            field,
            poisson,
            config.potentials,
            e_spec,
            i_spec,
            electrons,
            ions,
            surface,
            config.dt_s,
            push_ions=True,
            ec_gather=ec_gather,
            mp_config=MixedPrecisionConfig(enabled=True),
            initial_phi_v=phi_mp,
        )
        electrons, ions, surface, phi_mp = res.electrons, res.ions, res.surface_charge_c, res.phi_v

    sim_fp64.run(steps)
    ref_state = sim_fp64.state

    phi_scale = max(float(np.max(np.abs(ref_state.phi_v))), 300.0)
    phi_rel = float(np.max(np.abs(phi_mp - ref_state.phi_v))) / phi_scale
    assert phi_rel < 1.0e-3, f"phi_rel={phi_rel}"

    e_count_rel = abs(electrons.count - ref_state.electrons.count) / max(ref_state.electrons.count, 1)
    i_count_rel = abs(ions.count - ref_state.ions.count) / max(ref_state.ions.count, 1)
    assert e_count_rel < 1.0e-3, (electrons.count, ref_state.electrons.count)
    assert i_count_rel < 1.0e-3, (ions.count, ref_state.ions.count)

    ke_e_mp = kernels.kinetic_energy_j(e_spec, electrons)
    ke_e_ref = kernels.kinetic_energy_j(e_spec, ref_state.electrons)
    ke_i_mp = kernels.kinetic_energy_j(i_spec, ions)
    ke_i_ref = kernels.kinetic_energy_j(i_spec, ref_state.ions)
    assert abs(ke_e_mp - ke_e_ref) / ke_e_ref < 1.0e-3
    assert abs(ke_i_mp - ke_i_ref) / ke_i_ref < 1.0e-3


@pytest.mark.skipif(not _warp_cpu_available(), reason="Warp CPU device unavailable")
@pytest.mark.parametrize("ec_gather", [True, False])
def test_warp_cpu_runner_fused_vs_separate_and_fp64_reference(ec_gather: bool):
    grid = Grid2D(CFT_GEOMETRY, 12, 64)
    field = linear_psi_field_map(grid, 2.0)
    config = _collisionless_sim_config(grid, ec_gather=ec_gather, ion_subcycle=4, seed=21)
    sim_fp64 = Simulation(config, field, backend="cpu")
    init_state = sim_fp64.state
    masks = sim_fp64.masks

    fused_runner = MixedPrecisionPICRunner(
        masks, field, config.potentials, config.dt_s, config.macro_weight,
        poisson_config=PoissonConfig2D(method="direct", relative_tolerance=1.0e-10),
        device="cpu", ec_gather=ec_gather, fused_push_deposit=True, ion_subcycle=4,
    )
    separate_runner = MixedPrecisionPICRunner(
        masks, field, config.potentials, config.dt_s, config.macro_weight,
        poisson_config=PoissonConfig2D(method="direct", relative_tolerance=1.0e-10),
        device="cpu", ec_gather=ec_gather, fused_push_deposit=False, ion_subcycle=4,
    )
    fused_runner.load_particles(init_state.electrons, init_state.ions, surface_charge_c=init_state.surface_charge_c)
    separate_runner.load_particles(init_state.electrons, init_state.ions, surface_charge_c=init_state.surface_charge_c)

    steps = 20
    out_fused = fused_runner.run(steps, compact=True)
    out_sep = separate_runner.run(steps, compact=True)
    sim_fp64.run(steps)
    ref = sim_fp64.state

    # Fused push+deposit must be bitwise identical to separate deposit + push
    assert np.array_equal(out_fused["phi_v"], out_sep["phi_v"])
    assert np.array_equal(out_fused["surface_charge_c"], out_sep["surface_charge_c"])
    assert out_fused["electrons"] == out_sep["electrons"]
    assert out_fused["ions"] == out_sep["ions"]
    fe, fi = fused_runner.download_particles()
    se, si = separate_runner.download_particles()
    for attr in ("r_m", "z_m", "vr_m_per_s", "vt_m_per_s", "vz_m_per_s"):
        assert np.array_equal(getattr(fe, attr), getattr(se, attr)), attr
        assert np.array_equal(getattr(fi, attr), getattr(si, attr)), attr

    # Both must match full FP64 Simulation to < 1e-3
    phi_rel = float(np.max(np.abs(out_fused["phi_v"] - ref.phi_v))) / 300.0
    assert phi_rel < 1.0e-3, phi_rel
    assert abs(out_fused["electrons"] - ref.electrons.count) / max(ref.electrons.count, 1) < 1.0e-3
    assert abs(out_fused["ions"] - ref.ions.count) / max(ref.ions.count, 1) < 1.0e-3
    ke_e_ref = kernels.kinetic_energy_j(sim_fp64.backend.electron, ref.electrons)
    ke_i_ref = kernels.kinetic_energy_j(sim_fp64.backend.ion, ref.ions)
    assert abs(out_fused["kinetic_electron_j"] - ke_e_ref) / ke_e_ref < 1.0e-3
    assert abs(out_fused["kinetic_ion_j"] - ke_i_ref) / ke_i_ref < 1.0e-3

    # Also verify Warp CPU runner matches step_mixed_precision_cpu closely
    poisson = Poisson2D(masks, config.poisson)
    electrons_c = init_state.electrons.copy()
    ions_c = init_state.ions.copy()
    surf_c = init_state.surface_charge_c.copy()
    phi_c = init_state.phi_v.copy()
    for step_idx in range(steps):
        ion_step = (step_idx + 1) % 4 == 0
        res = step_mixed_precision_cpu(
            masks, field, poisson, config.potentials,
            sim_fp64.backend.electron, sim_fp64.backend.ion,
            electrons_c, ions_c, surf_c, config.dt_s,
            push_ions=ion_step, ion_dt_s=config.dt_s * 4, ec_gather=ec_gather,
            initial_phi_v=phi_c,
        )
        electrons_c, ions_c, surf_c, phi_c = res.electrons, res.ions, res.surface_charge_c, res.phi_v
    assert float(np.max(np.abs(out_fused["phi_v"] - phi_c))) / 300.0 < 1.0e-5
    assert out_fused["electrons"] == electrons_c.count
    assert out_fused["ions"] == ions_c.count


@pytest.mark.skipif(not _warp_cpu_available(), reason="Warp CPU device unavailable")
def test_warp_cpu_runner_plume_and_device_direct():
    geom = ChannelGeometry(
        2.0e-3, 0.0, 8.0e-3, 6.0e-3, 3.0e-3,
        plume_radius_m=6.0e-3, plume_length_m=4.0e-3, body_dielectric_radius_m=4.0e-3,
    )
    grid = Grid2D(geom, 12, 24)
    field = uniform_field_map(grid, 0.03)
    config = _collisionless_sim_config(grid, ec_gather=True, ion_subcycle=2, seed=31)
    sim_fp64 = Simulation(config, field, backend="cpu")
    init_state = sim_fp64.state

    runner = MixedPrecisionPICRunner(
        sim_fp64.masks, field, config.potentials, config.dt_s, config.macro_weight,
        poisson_config=PoissonConfig2D(method="device-direct", relative_tolerance=1.0e-10),
        device="cpu", ec_gather=True, fused_push_deposit=True, ion_subcycle=2, use_graph=False,
    )
    runner.load_particles(init_state.electrons, init_state.ions, surface_charge_c=init_state.surface_charge_c)
    out = runner.run(12, compact=True)
    sim_fp64.run(12)
    ref = sim_fp64.state

    assert float(np.max(np.abs(out["phi_v"] - ref.phi_v))) / 300.0 < 1.0e-3
    assert abs(out["electrons"] - ref.electrons.count) / max(ref.electrons.count, 1) < 1.0e-3
    assert abs(out["ions"] - ref.ions.count) / max(ref.ions.count, 1) < 1.0e-3


# ---------------------------------------------------------------------- CUDA tests (skipped on CPU-only runs)
@pytest.mark.skipif(not _warp_cuda_available(), reason="CUDA device unavailable")
def test_cuda_deposit_fixed_fp32_conservation_and_parity():
    grid = Grid2D(CFT_GEOMETRY, 12, 96)
    masks = build_mesh_masks(grid)
    field = linear_psi_field_map(grid, 2.0)
    electrons = _sample_plasma_particles(masks, 50_000, seed=101)
    q_states = np.array([1, 2, 3, 1, 1] * 10_000, dtype=np.int32)
    ions = ParticleArrays(
        electrons.r_m, electrons.z_m, electrons.vr_m_per_s, electrons.vt_m_per_s, electrons.vz_m_per_s,
        charge_state=q_states,
    )
    runner = MixedPrecisionPICRunner(
        masks, field, BoundaryPotentials(300.0, 0.0), dt_s=5.0e-12, macro_weight=2.0e6, device="cuda:0"
    )
    runner.load_particles(electrons, ions)
    q_e_gpu = runner.deposit("e")
    q_i_gpu = runner.deposit("i")
    q_e_cpu = deposit_fixed_fp32_cpu(masks, runner.electron, electrons)
    q_i_cpu = deposit_fixed_fp32_cpu(masks, runner.ion, ions)

    assert np.array_equal(q_e_gpu, q_e_cpu)
    assert np.array_equal(q_i_gpu, q_i_cpu)
    expected_e = electrons.count * runner.electron.charge_c * runner.macro_weight
    expected_i = int(q_states.sum()) * runner.ion.charge_c * runner.macro_weight
    assert abs(float(q_e_gpu.sum()) - expected_e) / abs(expected_e) < 1.0e-12
    assert abs(float(q_i_gpu.sum()) - expected_i) / abs(expected_i) < 1.0e-12


@pytest.mark.skipif(not _warp_cuda_available(), reason="CUDA device unavailable")
@pytest.mark.parametrize("ec_gather", [True, False])
def test_cuda_fused_push_and_deposit_parity_vs_separate_and_fp64(ec_gather: bool):
    grid = Grid2D(CFT_GEOMETRY, 12, 96)
    field = linear_psi_field_map(grid, 2.0)
    config = _collisionless_sim_config(grid, ec_gather=ec_gather, ion_subcycle=4, seed=105)
    sim_fp64 = Simulation(config, field, backend="cpu")
    init_state = sim_fp64.state
    masks = sim_fp64.masks

    fused = MixedPrecisionPICRunner(
        masks, field, config.potentials, config.dt_s, config.macro_weight,
        poisson_config=PoissonConfig2D(method="device-direct", relative_tolerance=1.0e-10),
        device="cuda:0", ec_gather=ec_gather, fused_push_deposit=True, ion_subcycle=4,
    )
    separate = MixedPrecisionPICRunner(
        masks, field, config.potentials, config.dt_s, config.macro_weight,
        poisson_config=PoissonConfig2D(method="device-direct", relative_tolerance=1.0e-10),
        device="cuda:0", ec_gather=ec_gather, fused_push_deposit=False, ion_subcycle=4,
    )
    fused.load_particles(init_state.electrons, init_state.ions, surface_charge_c=init_state.surface_charge_c)
    separate.load_particles(init_state.electrons, init_state.ions, surface_charge_c=init_state.surface_charge_c)

    steps = 40
    out_fused = fused.run(steps, compact=True)
    out_sep = separate.run(steps, compact=True)
    sim_fp64.run(steps)
    ref = sim_fp64.state

    # Fused push+deposit is bitwise identical to separate push + deposit on CUDA
    assert np.array_equal(out_fused["phi_v"], out_sep["phi_v"])
    assert np.array_equal(out_fused["surface_charge_c"], out_sep["surface_charge_c"])
    assert out_fused["electrons"] == out_sep["electrons"]
    assert out_fused["ions"] == out_sep["ions"]
    fe, fi = fused.download_particles()
    se, si = separate.download_particles()
    for attr in ("r_m", "z_m", "vr_m_per_s", "vt_m_per_s", "vz_m_per_s"):
        assert np.array_equal(getattr(fe, attr), getattr(se, attr)), attr
        assert np.array_equal(getattr(fi, attr), getattr(si, attr)), attr

    # Parity vs full FP64 Simulation
    assert float(np.max(np.abs(out_fused["phi_v"] - ref.phi_v))) / 300.0 < 1.0e-3
    assert abs(out_fused["electrons"] - ref.electrons.count) / max(ref.electrons.count, 1) < 1.0e-3
    assert abs(out_fused["ions"] - ref.ions.count) / max(ref.ions.count, 1) < 1.0e-3
    ke_e_ref = kernels.kinetic_energy_j(sim_fp64.backend.electron, ref.electrons)
    ke_i_ref = kernels.kinetic_energy_j(sim_fp64.backend.ion, ref.ions)
    assert abs(out_fused["kinetic_electron_j"] - ke_e_ref) / ke_e_ref < 1.0e-3
    assert abs(out_fused["kinetic_ion_j"] - ke_i_ref) / ke_i_ref < 1.0e-3
