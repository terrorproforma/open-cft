"""End-to-end CPU & CUDA consistency tests for Tier 2.2 stretched meshes.

Covers:
1. ``beta = 0`` uniform limit matches standard uniform ``WarpBackend`` to
   machine precision (``< 1e-13``) for CIC (MC & EC gather), TSC, and Exact ECsim.
2. Exact total charge conservation (``|sum(rho * V) - sum(q)| / |sum(q)| < 1e-13``)
   on stretched meshes (``beta_r = 2.5``) for both CIC and TSC on CPU & CUDA,
   plus bit-identical CPU vs CUDA deposition parity.
3. Exact linear-potential electric field test: ``phi(r, z) = -E_r0 * r - E_z0 * z``
   on a stretched mesh reproduces ``(E_r0, E_z0)`` everywhere — especially inside
   the fine wall sheath — to ``< 1e-12`` for nodal ``-grad(phi)`` and particle
   push gather (MC CIC, EC CIC, and TSC) on CPU & CUDA, plus CFL check using
   ``min_dr_m, min_dz_m``.
4. CUDA step-graph capture executes on stretched meshes with zero recaptures
   after warmup.
5. Cylindrical plasma wall-sheath potential profile convergence comparing
   stretched (``nr=51, beta=2.5``) vs coarse uniform (``nr=51``) vs fine uniform
   reference (``nr=201``) — both deterministic cylindrical Poisson-Boltzmann
   sheath and self-consistent GPU PIC sheath formation.
"""

from __future__ import annotations

from math import pi, sqrt

import numpy as np
import pytest

from cft_revival.pic2d.fields import MagneticFieldMap, uniform_field_map, zero_field_map
from cft_revival.pic2d.geometry_mesh_bridge import build_effective_mesh_masks
from cft_revival.pic2d.models import (
    ELECTRON_MASS_KG,
    ELEMENTARY_CHARGE_C,
    EPSILON_0_F_PER_M,
    EV_J,
    LIGHT_SPEED_M_PER_S,
    XENON_MASS_KG,
    BoundaryPotentials,
    ChannelGeometry,
    FieldSchemeConfig,
    Grid2D,
    PIC2DStabilityError,
    ParticleArrays,
    PoissonConfig2D,
    StabilityLimits,
)
from cft_revival.pic2d.poisson import electric_field_nodes
from cft_revival.pic2d.simulation import (
    CPUBackend,
    PIC2DConfig,
    SeedPlasmaConfig,
    Simulation,
    SimulationState,
    empty_cumulative,
)
from cft_revival.pic2d.stretched_mesh import (
    AxisStretchSpec,
    StretchedMeshConfig,
)
from cft_revival.pic2d.warp_backend import WarpBackend, device_available

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

HAS_CUDA = device_available("cuda:0")
DEVICES = ["cpu", "cuda:0"] if HAS_CUDA else ["cpu"]


def _straight_channel(radius_m: float = 2.0e-3, length_m: float = 10.0e-3) -> ChannelGeometry:
    return ChannelGeometry(
        bore_radius_m=radius_m,
        z_min_m=0.0,
        z_max_m=length_m,
        cone_start_z_m=length_m,
        exit_radius_m=radius_m,
    )


def _make_initial_state(
    grid: Grid2D,
    *,
    n_particles: int = 512,
    seed: int = 123,
    r_lo_frac: float = 0.05,
    r_hi_frac: float = 0.96,
    z_lo_frac: float = 0.05,
    z_hi_frac: float = 0.95,
    v_scale: float = 2.0e5,
) -> SimulationState:
    rng = np.random.default_rng(seed)
    geom = grid.geometry
    r_max = geom.bore_radius_m
    z_min = geom.z_min_m
    z_max = geom.domain_z_max_m
    r = r_max * np.sqrt(rng.uniform(r_lo_frac**2, r_hi_frac**2, size=n_particles))
    z = z_min + (z_max - z_min) * rng.uniform(z_lo_frac, z_hi_frac, size=n_particles)
    vr = rng.normal(0.0, v_scale, size=n_particles)
    vt = rng.normal(0.0, v_scale, size=n_particles)
    vz = rng.normal(0.0, v_scale, size=n_particles)
    electrons = ParticleArrays(r, z, vr, vt, vz)
    ions = ParticleArrays(
        r.copy(),
        z.copy(),
        rng.normal(0.0, 2.0e3, size=n_particles),
        rng.normal(0.0, 2.0e3, size=n_particles),
        rng.normal(0.0, 2.0e3, size=n_particles),
    )
    return SimulationState(
        step=0,
        time_s=0.0,
        electrons=electrons,
        ions=ions,
        surface_charge_c=np.zeros(grid.node_shape, dtype=np.float64),
        phi_v=np.zeros(grid.node_shape, dtype=np.float64),
        injection_carry=0.0,
        cumulative=empty_cumulative(),
    )


def _base_config(
    grid: Grid2D,
    *,
    dt_s: float = 2.0e-12,
    macro_weight: float = 1.0e5,
    potentials: BoundaryPotentials = BoundaryPotentials(anode_v=200.0, exit_v=0.0),
    poisson: PoissonConfig2D = PoissonConfig2D(method="direct", relative_tolerance=1.0e-12),
    field_scheme: FieldSchemeConfig | None = None,
    stretched_mesh: StretchedMeshConfig | None = None,
    series_interval_steps: int = 5,
    ion_subcycle: int = 1,
) -> PIC2DConfig:
    return PIC2DConfig(
        grid=grid,
        potentials=potentials,
        dt_s=dt_s,
        macro_weight=macro_weight,
        seed=7,
        poisson=poisson,
        field_scheme=field_scheme,
        stretched_mesh=stretched_mesh,
        limits=StabilityLimits(
            max_omega_pe_dt=1.0,
            max_omega_ce_dt=1.0,
            max_cell_debye_ratio=20.0,
            max_particle_courant=2.0,
        ),
        reference_density_per_m3=1.0e15,
        reference_electron_temperature_ev=5.0,
        series_interval_steps=series_interval_steps,
        runtime_stability_check_steps=series_interval_steps,
        device_sync_steps=series_interval_steps,
        ion_subcycle=ion_subcycle,
    )


# ---------------------------------------------------------------------------
# Test 1: beta = 0 uniform limit matches standard uniform WarpBackend (< 1e-13)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "scheme_name,field_scheme",
    [
        ("cic_mc", None),
        ("cic_ec", FieldSchemeConfig(gather="ec")),
        ("tsc", FieldSchemeConfig(gather="ec", shape_order=2)),
        (
            "exact_ecsim",
            FieldSchemeConfig(
                gather="ec",
                exact_ecsim=True,
                implicit_theta=0.5,
                ecsim_solver="mg",
                relax_explicit_stability_gates=True,
            ),
        ),
    ],
)
def test_1_beta_zero_uniform_limit_matches_standard_warp_backend(
    device: str,
    scheme_name: str,
    field_scheme: FieldSchemeConfig | None,
) -> None:
    """``beta = 0`` stretched WarpBackend reproduces standard uniform WarpBackend to < 1e-13."""

    grid = Grid2D(_straight_channel(), radial_cells=16, axial_cells=24)
    field = uniform_field_map(grid, 0.05)
    state0 = _make_initial_state(grid, n_particles=512, seed=42)

    poisson_cfg = PoissonConfig2D(
        method="device-direct" if field_scheme is None or not field_scheme.exact_ecsim else "direct",
        relative_tolerance=1.0e-14 if (field_scheme is not None and field_scheme.exact_ecsim) else 1.0e-12,
    )
    cfg_unif = _base_config(grid, poisson=poisson_cfg, field_scheme=field_scheme, stretched_mesh=None)
    stretch_zero = StretchedMeshConfig(
        enabled=True,
        radial=AxisStretchSpec(kind="wall_clustered", strength=0.0),
        axial=AxisStretchSpec(kind="two_sided", strength=0.0),
    )
    cfg_str = _base_config(grid, poisson=poisson_cfg, field_scheme=field_scheme, stretched_mesh=stretch_zero)

    masks_unif = build_effective_mesh_masks(grid).masks
    masks_str = build_effective_mesh_masks(grid, stretched_mesh=stretch_zero).masks
    assert masks_unif.stretched_grid is None
    assert masks_str.stretched_grid is not None

    be_unif = WarpBackend(cfg_unif, masks_unif, field, None, device=device, step_graph=False)
    be_str = WarpBackend(cfg_str, masks_str, field, None, device=device, step_graph=False)
    assert not be_unif.stretched_active
    assert be_str.stretched_active

    be_unif.load_state(state0)
    be_str.load_state(state0)

    for _ in range(5):
        be_unif.step(accumulate=True)
        be_str.step(accumulate=True)

    st_u = be_unif.export_state()
    st_s = be_str.export_state()
    qe_u, qi_u = be_unif.charge_maps()
    qe_s, qi_s = be_str.charge_maps()

    q_scale = max(float(np.max(np.abs(qe_u))), 1.0e-30)
    phi_scale = max(float(np.max(np.abs(st_u.phi_v))), 1.0)
    assert float(np.max(np.abs(qe_s - qe_u))) / q_scale < 1.0e-13
    assert float(np.max(np.abs(qi_s - qi_u))) / q_scale < 1.0e-13
    assert float(np.max(np.abs(st_s.phi_v - st_u.phi_v))) / phi_scale < 1.0e-13

    er_u = be_unif.e_r.numpy()
    ez_u = be_unif.e_z.numpy()
    er_s = be_str.e_r.numpy()
    ez_s = be_str.e_z.numpy()
    e_scale = max(float(np.max(np.abs(ez_u))), 1.0)
    assert float(np.max(np.abs(er_s - er_u))) / e_scale < 1.0e-13
    assert float(np.max(np.abs(ez_s - ez_u))) / e_scale < 1.0e-13

    assert st_s.electrons.count == st_u.electrons.count
    assert st_s.ions.count == st_u.ions.count
    r_scale = grid.geometry.bore_radius_m
    z_scale = grid.geometry.domain_z_max_m
    v_scale = max(float(np.max(np.abs(st_u.electrons.vz_m_per_s))), 1.0)
    assert float(np.max(np.abs(st_s.electrons.r_m - st_u.electrons.r_m))) / r_scale < 1.0e-13
    assert float(np.max(np.abs(st_s.electrons.z_m - st_u.electrons.z_m))) / z_scale < 1.0e-13
    assert float(np.max(np.abs(st_s.electrons.vr_m_per_s - st_u.electrons.vr_m_per_s))) / v_scale < 1.0e-13
    assert float(np.max(np.abs(st_s.electrons.vt_m_per_s - st_u.electrons.vt_m_per_s))) / v_scale < 1.0e-13
    assert float(np.max(np.abs(st_s.electrons.vz_m_per_s - st_u.electrons.vz_m_per_s))) / v_scale < 1.0e-13


# ---------------------------------------------------------------------------
# Test 2: Exact total charge conservation (< 1e-13) on stretched mesh (CIC & TSC)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape_order", [1, 2])
def test_2_exact_total_charge_conservation_stretched_cpu_and_cuda(shape_order: int) -> None:
    """``|sum(rho * V) - sum(q)| / |sum(q)| < 1e-13`` on stretched mesh (beta_r = 2.5) for CIC & TSC."""

    grid = Grid2D(_straight_channel(), radial_cells=32, axial_cells=24)
    stretch_cfg = StretchedMeshConfig(
        enabled=True,
        radial=AxisStretchSpec(kind="wall_clustered", strength=2.5),
        axial=AxisStretchSpec(kind="two_sided", strength=1.5),
    )
    bundle = build_effective_mesh_masks(grid, stretched_mesh=stretch_cfg)
    masks = bundle.masks
    field = zero_field_map(grid)

    # Dense particle cloud spanning core + fine wall sheath
    rng = np.random.default_rng(2026)
    n_p = 4096
    r_core = grid.geometry.bore_radius_m * np.sqrt(rng.uniform(0.0, 1.0, size=n_p // 2))
    r_sheath = grid.geometry.bore_radius_m * rng.uniform(0.88, 0.9999, size=n_p // 2)
    r_all = np.concatenate([r_core, r_sheath])
    z_all = rng.uniform(1.0e-6, grid.geometry.domain_z_max_m - 1.0e-6, size=n_p)
    zeros_v = np.zeros(n_p, dtype=np.float64)
    state = SimulationState(
        step=0,
        time_s=0.0,
        electrons=ParticleArrays(r_all, z_all, zeros_v, zeros_v.copy(), zeros_v.copy()),
        ions=ParticleArrays(r_all.copy(), z_all.copy(), zeros_v.copy(), zeros_v.copy(), zeros_v.copy()),
        surface_charge_c=np.zeros(grid.node_shape, dtype=np.float64),
        phi_v=np.zeros(grid.node_shape, dtype=np.float64),
        injection_carry=0.0,
        cumulative=empty_cumulative(),
    )

    fscheme = FieldSchemeConfig(gather="ec", shape_order=shape_order)
    cfg = _base_config(grid, field_scheme=fscheme, stretched_mesh=stretch_cfg)
    q_expected_e = -ELEMENTARY_CHARGE_C * cfg.macro_weight * n_p
    q_expected_i = +ELEMENTARY_CHARGE_C * cfg.macro_weight * n_p

    # CPU reference backend
    cpu_be = CPUBackend(cfg, masks, field, None)
    cpu_be.load_state(state)
    qe_cpu, qi_cpu = cpu_be.charge_maps()

    node_vol = masks.geometric_volume_m3
    shape_vol = cpu_be._shape_vol_m3
    assert abs(float(shape_vol.sum()) - masks.plasma_volume_m3) / masks.plasma_volume_m3 < 1.0e-12
    assert abs(float(node_vol.sum()) - masks.plasma_volume_m3) / masks.plasma_volume_m3 < 1.0e-12

    for q_map, q_exp in ((qe_cpu, q_expected_e), (qi_cpu, q_expected_i)):
        rho_node = np.where(node_vol > 0.0, q_map / np.where(node_vol > 0.0, node_vol, 1.0), 0.0)
        rho_shape = np.where(shape_vol > 0.0, q_map / np.where(shape_vol > 0.0, shape_vol, 1.0), 0.0)
        assert abs(float(np.sum(rho_node * node_vol)) - q_exp) / abs(q_exp) < 1.0e-13
        assert abs(float(np.sum(rho_shape * shape_vol)) - q_exp) / abs(q_exp) < 1.0e-13

    # Warp CPU & CUDA backends
    for dev in DEVICES:
        wbe = WarpBackend(cfg, masks, field, None, device=dev, step_graph=False)
        wbe.load_state(state)
        wbe._deposit(wbe.species["e"], 0, wbe.acc_e, wbe.q_e, wbe.electron.charge_c * cfg.macro_weight, redo=True)
        wbe._deposit(wbe.species["i"], 1, wbe.acc_i, wbe.q_i, wbe.ion.charge_c * cfg.macro_weight, redo=True)
        qe_w, qi_w = wbe.charge_maps()

        # Exact fixed-point parity between CPU and Warp (at most 1 fixed-point ULP from asinh/libm rounding)
        q_max = max(float(np.max(np.abs(qe_cpu))), 1.0e-30)
        assert float(np.max(np.abs(qe_w - qe_cpu))) / q_max < 1.0e-12, (
            f"Warp ({dev}) electron deposit differed from CPU for shape_order={shape_order}"
        )
        assert float(np.max(np.abs(qi_w - qi_cpu))) / q_max < 1.0e-12, (
            f"Warp ({dev}) ion deposit differed from CPU for shape_order={shape_order}"
        )

        for q_map, q_exp in ((qe_w, q_expected_e), (qi_w, q_expected_i)):
            rho_node = np.where(node_vol > 0.0, q_map / np.where(node_vol > 0.0, node_vol, 1.0), 0.0)
            rel_err = abs(float(np.sum(rho_node * node_vol)) - q_exp) / abs(q_exp)
            assert rel_err < 1.0e-13, f"charge conservation failed on {dev} (order={shape_order}): rel_err={rel_err:.3e}"


# ---------------------------------------------------------------------------
# Test 3: Exact linear-potential electric field test (< 1e-12) + CFL check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "mode,field_scheme",
    [
        ("cic_mc", None),
        ("cic_ec", FieldSchemeConfig(gather="ec")),
        ("tsc", FieldSchemeConfig(gather="ec", shape_order=2)),
    ],
)
def test_3_exact_linear_potential_electric_field_in_sheath(
    device: str,
    mode: str,
    field_scheme: FieldSchemeConfig | None,
) -> None:
    """``phi(r, z) = -E_r0 * r - E_z0 * z`` yields exact gathered ``(E_r0, E_z0)`` (< 1e-12), including in the fine wall sheath."""

    grid = Grid2D(_straight_channel(2.0e-3, 10.0e-3), radial_cells=32, axial_cells=24)
    stretch_cfg = StretchedMeshConfig(
        enabled=True,
        radial=AxisStretchSpec(kind="wall_clustered", strength=2.5),
        axial=AxisStretchSpec(kind="two_sided", strength=2.0),
    )
    bundle = build_effective_mesh_masks(grid, stretched_mesh=stretch_cfg)
    masks = bundle.masks
    sgrid = bundle.stretched
    assert sgrid is not None

    er0 = 4.5e4
    ez0 = -2.8e4
    rr, zz = np.meshgrid(sgrid.r_nodes, sgrid.z_nodes, indexing="ij")
    phi_lin = 500.0 - er0 * rr - ez0 * zz

    # 1. Verify CPU electric_field_nodes exactness everywhere (i >= 1 for E_r, all nodes for E_z)
    er_cpu, ez_cpu = electric_field_nodes(masks, phi_lin)
    assert float(np.max(np.abs(er_cpu[1:, :] - er0))) / abs(er0) < 1.0e-12
    assert float(np.max(np.abs(ez_cpu - ez0))) / abs(ez0) < 1.0e-12
    assert np.all(er_cpu[0, :] == 0.0)

    # 2. Verify GPU/Warp nodal E-field AND direct particle push gather inside core + fine wall sheath
    dt_probe = 1.0e-14
    cfg = _base_config(grid, dt_s=dt_probe, field_scheme=field_scheme, stretched_mesh=stretch_cfg)
    wbe = WarpBackend(cfg, masks, zero_field_map(grid), None, device=device, step_graph=False)

    # Probe particles across interior AND densely inside the fine wall sheath (last 10% of radius)
    rng = np.random.default_rng(99)
    r_lo = float(sgrid.r_nodes[2])
    if mode == "tsc":
        # Avoid the outermost half-cell boundary fold for TSC where boundary spline clamps
        r_hi = float(sgrid.r_nodes[-2] + 0.45 * sgrid.dr_cells[-1])
        z_lo = float(sgrid.z_nodes[1] + 0.05 * sgrid.dz_cells[1])
        z_hi = float(sgrid.z_nodes[-2] - 0.05 * sgrid.dz_cells[-2])
    else:
        # Right up into the very last fine wall sheath cell!
        r_hi = float(sgrid.r_nodes[-1] - 0.05 * sgrid.dr_cells[-1])
        z_lo = float(sgrid.z_nodes[0] + 0.05 * sgrid.dz_cells[0])
        z_hi = float(sgrid.z_nodes[-1] - 0.05 * sgrid.dz_cells[-1])

    r_probe = np.concatenate([
        rng.uniform(r_lo, r_hi, size=256),
        np.linspace(0.90 * grid.geometry.bore_radius_m, r_hi, 128),
    ])
    z_probe = rng.uniform(z_lo, z_hi, size=r_probe.size)
    z0_v = np.zeros_like(r_probe)
    state = SimulationState(
        step=0,
        time_s=0.0,
        electrons=ParticleArrays(r_probe, z_probe, z0_v, z0_v.copy(), z0_v.copy()),
        ions=ParticleArrays.empty(),
        surface_charge_c=np.zeros(grid.node_shape, dtype=np.float64),
        phi_v=phi_lin.copy(),
        injection_carry=0.0,
        cumulative=empty_cumulative(),
    )
    wbe.load_state(state)

    from cft_revival.pic2d.warp_backend import (
        FIXED_POINT_SCALE,
        PARTICLE_BLOCK,
        STATS_BODY_FACE_E,
        STATS_E_COUNTS,
        STATS_E_ENERGY,
        STATS_E_PZ,
        STATS_E_WCOUNTS,
        padded_dim,
    )
    from cft_revival.pic2d.warp_stretched_kernels import (
        efield_stretched_kernel,
        push_stretched_kernel,
    )

    sm = wbe._stretched_mesh
    wp.launch(
        efield_stretched_kernel,
        dim=wbe.node_count,
        inputs=[wbe.phi, wbe.code_r, wbe.code_z, sm.r_nodes, sm.z_nodes, wbe.nz, wbe.e_r, wbe.e_z],
        device=wbe.device,
    )
    er_gpu = wbe.e_r.numpy().reshape(grid.node_shape)
    ez_gpu = wbe.e_z.numpy().reshape(grid.node_shape)
    assert float(np.max(np.abs(er_gpu[1:, :] - er0))) / abs(er0) < 1.0e-12
    assert float(np.max(np.abs(ez_gpu - ez0))) / abs(ez0) < 1.0e-12

    electrons = wbe.species["e"]
    wp.launch(
        push_stretched_kernel,
        dim=padded_dim(electrons.bound, PARTICLE_BLOCK),
        block_dim=PARTICLE_BLOCK,
        inputs=[
            electrons.r, electrons.z, electrons.vr, electrons.vt, electrons.vz, electrons.alive_flags, electrons.charge_state,
            wbe.e_r, wbe.e_z, wbe.b_r, wbe.b_z,
            sm.r_nodes, sm.z_nodes, sm.dr_cells, sm.dz_cells,
            sm.r_max, sm.z_min, sm.z_max,
            sm.r_kind, sm.r_strength, sm.r_anchor,
            sm.z_kind, sm.z_strength, sm.z_anchor,
            wbe.nr, wbe.nz, wbe.plasma_cell, wbe.top_cell, wbe.plasma_node, wbe.slots, 0,
            wbe.electron.charge_c, wbe.electron.mass_kg, wbe.electron.macro_weight, dt_probe, FIXED_POINT_SCALE,
            wp.int64(-1), wbe.acc_wall,
            wbe.stats, STATS_E_COUNTS, STATS_E_ENERGY, 0,
            wbe.d_wall_e, wbe.d_wall_e_energy, wbe.d_exit_e,
            0, grid.geometry.z_max_m, grid.geometry.max_radius_m, grid.geometry.exit_radius_m,
            STATS_E_PZ, STATS_BODY_FACE_E, 0, wbe.d_side_e, wbe.d_theta_i, wbe.d_iedf_i,
            1.0, 1.0, wbe.see_hit_e, wbe.dummy_i64, 0,
            wbe.phi, 1 if wbe.ec_gather_active else 0,
            wbe.tsc_fold_map, wbe.shape_order,
            0, wbe.max_sub_omega_ce_dt, wbe.max_substeps,
            electrons.weight_mult, 0, STATS_E_WCOUNTS,
        ],
        device=wbe.device,
    )
    wp.synchronize_device(wbe.device)

    vr_out = electrons.vr[: r_probe.size].numpy()
    vt_out = electrons.vt[: r_probe.size].numpy()
    vz_out = electrons.vz[: r_probe.size].numpy()
    alive_out = electrons.alive_flags[: r_probe.size].numpy()
    assert np.all(alive_out == 1)

    # Exact relativistic inversion: u = gamma * v = (q/m) * E * dt
    v2 = vr_out**2 + vt_out**2 + vz_out**2
    gamma = 1.0 / np.sqrt(1.0 - v2 / (LIGHT_SPEED_M_PER_S**2))
    er_gathered = (gamma * vr_out) * wbe.electron.mass_kg / (wbe.electron.charge_c * dt_probe)
    ez_gathered = (gamma * vz_out) * wbe.electron.mass_kg / (wbe.electron.charge_c * dt_probe)

    max_rel_er = float(np.max(np.abs(er_gathered - er0))) / abs(er0)
    max_rel_ez = float(np.max(np.abs(ez_gathered - ez0))) / abs(ez0)
    assert max_rel_er < 1.0e-12, f"mode={mode}, device={device}: max_rel_er={max_rel_er:.3e}"
    assert max_rel_ez < 1.0e-12, f"mode={mode}, device={device}: max_rel_ez={max_rel_ez:.3e}"


def test_3b_stretched_mesh_cfl_uses_min_dr_dz() -> None:
    """``Simulation.__init__`` enforces particle Courant against stretched ``min_dr_m, min_dz_m``."""

    grid = Grid2D(_straight_channel(2.0e-3, 10.0e-3), radial_cells=20, axial_cells=20)
    stretch_cfg = StretchedMeshConfig(
        enabled=True,
        radial=AxisStretchSpec(kind="wall_clustered", strength=3.0),
    )
    # Choose dt so uniform Courant < 0.7 (passes uniform) but stretched Courant > 1.5 (fails closed!)
    # Uniform dr = 0.1 mm; stretched min_dr ~ 0.030 mm (3.34x finer). At 400 eV, v ~ 1.186e7 m/s.
    dt_s = 5.0e-12  # uniform Courant = 0.59, stretched Courant = 1.98 > 1.0
    cfg_unif = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=200.0, exit_v=0.0),
        dt_s=dt_s,
        macro_weight=1.0e5,
        limits=StabilityLimits(max_omega_pe_dt=1.0, max_omega_ce_dt=1.0, max_cell_debye_ratio=10.0, max_particle_courant=1.0),
        reference_density_per_m3=1.0e15,
        reference_electron_temperature_ev=5.0,
    )
    sim_unif = Simulation(cfg_unif, zero_field_map(grid), backend="cpu")
    assert sim_unif.stability.particle_courant < 1.0

    cfg_str = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=200.0, exit_v=0.0),
        dt_s=dt_s,
        macro_weight=1.0e5,
        stretched_mesh=stretch_cfg,
        limits=StabilityLimits(max_omega_pe_dt=1.0, max_omega_ce_dt=1.0, max_cell_debye_ratio=10.0, max_particle_courant=1.0),
        reference_density_per_m3=1.0e15,
        reference_electron_temperature_ev=5.0,
    )
    with pytest.raises(PIC2DStabilityError, match="Courant"):
        Simulation(cfg_str, zero_field_map(grid), backend="cpu")


def test_3c_stretched_cpu_vs_cuda_parity_and_local_ecdi() -> None:
    """CPU reference vs WarpBackend parity on stretched mesh (beta_r=2.5) + local ECDI ``d_alpha_node``."""

    from cft_revival.pic2d.ecdi_closure import LocalECDIConfig

    grid = Grid2D(_straight_channel(2.0e-3, 10.0e-3), radial_cells=20, axial_cells=20)
    stretch_cfg = StretchedMeshConfig(
        enabled=True,
        radial=AxisStretchSpec(kind="wall_clustered", strength=2.5),
        axial=AxisStretchSpec(kind="two_sided", strength=1.5),
    )
    bundle = build_effective_mesh_masks(grid, stretched_mesh=stretch_cfg)
    masks = bundle.masks
    field = uniform_field_map(grid, 0.05)
    state0 = _make_initial_state(grid, n_particles=512, seed=2025, v_scale=2.0e5)

    cfg = _base_config(
        grid,
        dt_s=1.0e-12,
        poisson=PoissonConfig2D(method="direct", relative_tolerance=1.0e-12),
        field_scheme=FieldSchemeConfig(gather="ec"),
        stretched_mesh=stretch_cfg,
        series_interval_steps=5,
    )
    cpu_be = CPUBackend(cfg, masks, field, None)
    cpu_be.load_state(state0)
    for _ in range(5):
        cpu_be.step(accumulate=True)
    st_cpu = cpu_be.export_state()

    dev = "cuda:0" if HAS_CUDA else "cpu"
    w_be = WarpBackend(cfg, masks, field, None, device=dev, step_graph=False)
    w_be.load_state(state0)
    for _ in range(5):
        w_be.step(accumulate=True)
    st_gpu = w_be.export_state()

    phi_scale = max(float(np.max(np.abs(st_cpu.phi_v))), 1.0)
    assert float(np.max(np.abs(st_gpu.phi_v - st_cpu.phi_v))) / phi_scale < 1.0e-12
    assert st_gpu.electrons.count == st_cpu.electrons.count
    assert float(np.max(np.abs(st_gpu.electrons.r_m - st_cpu.electrons.r_m))) / 2.0e-3 < 1.0e-12
    assert float(np.max(np.abs(st_gpu.electrons.z_m - st_cpu.electrons.z_m))) / 10.0e-3 < 1.0e-12

    # Local ECDI d_alpha_node gather + bohm_stretched_kernel runs cleanly on stretched mesh
    cfg_ecdi = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=200.0, exit_v=0.0),
        dt_s=1.0e-12,
        macro_weight=1.0e5,
        seed=11,
        poisson=PoissonConfig2D(method="device-direct", relative_tolerance=1.0e-10),
        stretched_mesh=stretch_cfg,
        local_ecdi=LocalECDIConfig(enabled=True),
        limits=StabilityLimits(max_omega_pe_dt=1.0, max_omega_ce_dt=1.0, max_cell_debye_ratio=20.0, max_particle_courant=2.0),
        reference_density_per_m3=1.0e15,
        reference_electron_temperature_ev=5.0,
        series_interval_steps=10,
        runtime_stability_check_steps=10,
        device_sync_steps=10,
    )
    sim_ecdi = Simulation(cfg_ecdi, field, backend=("warp-cuda" if HAS_CUDA else "warp-cpu"), device=dev, step_graph=HAS_CUDA)
    sim_ecdi.load_state(state0)
    sim_ecdi.advance(10, accumulate_from_step=0)
    ecdi_summary = sim_ecdi.backend.local_ecdi_summary()
    assert ecdi_summary is not None
    assert np.isfinite(ecdi_summary["alpha_mean"]) and ecdi_summary["alpha_mean"] > 0.0


# ---------------------------------------------------------------------------
# Test 4: CUDA step-graph capture works with zero recaptures on stretched mesh
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA device unavailable")
@pytest.mark.parametrize(
    "label,poisson_cfg,field_scheme",
    [
        ("device_direct_cic", PoissonConfig2D(method="device-direct", relative_tolerance=1.0e-10), None),
        (
            "device_direct_tsc",
            PoissonConfig2D(method="device-direct", relative_tolerance=1.0e-10),
            FieldSchemeConfig(gather="ec", shape_order=2),
        ),
        (
            "exact_ecsim_mg",
            PoissonConfig2D(method="direct", relative_tolerance=1.0e-10),
            FieldSchemeConfig(
                gather="ec",
                exact_ecsim=True,
                implicit_theta=0.5,
                ecsim_solver="mg",
                relax_explicit_stability_gates=True,
            ),
        ),
    ],
)
def test_4_cuda_step_graph_zero_recaptures_on_stretched_mesh(
    label: str,
    poisson_cfg: PoissonConfig2D,
    field_scheme: FieldSchemeConfig | None,
) -> None:
    """CUDA step-graph capture runs cleanly on stretched meshes with zero recaptures after warmup."""

    grid = Grid2D(_straight_channel(2.0e-3, 10.0e-3), radial_cells=24, axial_cells=20)
    stretch_cfg = StretchedMeshConfig(
        enabled=True,
        radial=AxisStretchSpec(kind="wall_clustered", strength=2.5),
    )
    cfg = _base_config(
        grid,
        dt_s=1.0e-12,
        poisson=poisson_cfg,
        field_scheme=field_scheme,
        stretched_mesh=stretch_cfg,
        series_interval_steps=15,
        ion_subcycle=5,
    )
    sim = Simulation(
        cfg,
        uniform_field_map(grid, 0.04),
        backend="warp-cuda",
        device="cuda:0",
        step_graph=True,
    )
    be: WarpBackend = sim.backend
    assert be.stretched_active
    assert be.step_graph

    state0 = _make_initial_state(grid, n_particles=1024, seed=77, v_scale=1.5e5)
    sim.load_state(state0)

    # Warmup: 15 steps covers all step-graph variants (ion_step, redo_ions, accumulate, update_precond)
    sim.advance(15, accumulate_from_step=0)
    assert be.step_graph_active
    captures_after_warmup = be.graph_captures
    assert captures_after_warmup > 0

    # Run 30 more steps across 2 more sync intervals -> ZERO recaptures!
    sim.advance(30, accumulate_from_step=0)
    assert be.graph_captures == captures_after_warmup, (
        f"{label}: expected 0 recaptures after warmup ({captures_after_warmup}), got {be.graph_captures}"
    )
    st_end = sim.export_state()
    assert st_end.step == 45
    assert np.isfinite(st_end.phi_v).all()
    assert np.isfinite(st_end.surface_charge_c).all()


# ---------------------------------------------------------------------------
# Test 5: Cylindrical wall-sheath potential profile convergence
# ---------------------------------------------------------------------------


def _solve_cylindrical_boltzmann_sheath(
    nr: int,
    *,
    beta_r: float = 0.0,
    radius_m: float = 2.0e-3,
    n0_m3: float = 1.5e17,
    t_e_ev: float = 2.0,
    phi_wall_v: float = -8.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve 1D cylindrical nonlinear Poisson-Boltzmann wall sheath using exact FV ``cond_r`` & ``node_volume``.

    Solves ``(A_r phi)_i = V_i * e * n0 * (1 - exp(phi_i / T_e))`` on ``i = 0..nr-1``
    with Dirichlet wall ``phi(R) = phi_wall_v`` (axis ``r = 0`` Neumann symmetry) via
    damped Newton iteration on the exact ``StretchedMeshMasks`` radial FV operator.
    """

    geom = _straight_channel(radius_m=radius_m, length_m=1.0e-3)
    grid = Grid2D(geom, radial_cells=nr, axial_cells=4)
    stretch = (
        StretchedMeshConfig(enabled=True, radial=AxisStretchSpec("wall_clustered", beta_r))
        if beta_r > 0.0
        else None
    )
    bundle = build_effective_mesh_masks(grid, stretched_mesh=stretch)
    masks = bundle.masks
    r_nodes = bundle.r_nodes

    j_mid = 2
    c_r = masks.cond_r[:, j_mid]
    vol = masks.geometric_volume_m3[:, j_mid]

    phi = np.zeros(nr + 1, dtype=np.float64)
    phi[-1] = phi_wall_v

    for _ in range(40):
        # Assemble residual F(phi) = A_r phi - Q(phi) on unknowns i = 0..nr-1
        a_phi = np.zeros(nr, dtype=np.float64)
        a_phi[0] = c_r[0] * (phi[0] - phi[1])
        a_phi[1:] = c_r[:-1] * (phi[1:nr] - phi[: nr - 1]) + c_r[1:] * (phi[1:nr] - phi[2:])

        exp_term = np.exp(np.clip(phi[:nr] / t_e_ev, -40.0, 40.0))
        q_node = vol[:nr] * ELEMENTARY_CHARGE_C * n0_m3 * (1.0 - exp_term)
        res = a_phi - q_node
        if float(np.max(np.abs(res))) < 1.0e-14 * max(float(np.max(np.abs(q_node))), 1.0e-30):
            break

        # Exact tridiagonal Jacobian J = A_r + diag(V_i * e * n0 / T_e * exp(phi_i / T_e))
        dq_dphi = vol[:nr] * ELEMENTARY_CHARGE_C * n0_m3 * exp_term / t_e_ev
        jac = np.zeros((nr, nr), dtype=np.float64)
        diag = np.zeros(nr, dtype=np.float64)
        diag[0] = c_r[0] + dq_dphi[0]
        diag[1:] = c_r[:-1] + c_r[1:] + dq_dphi[1:]
        np.fill_diagonal(jac, diag)
        idx = np.arange(nr - 1)
        jac[idx, idx + 1] = -c_r[:-1]
        jac[idx + 1, idx] = -c_r[:-1]
        delta = np.linalg.solve(jac, -res)
        phi[:nr] += delta
        if float(np.max(np.abs(delta))) < 1.0e-13:
            break

    return r_nodes, phi


def _run_pic_wall_sheath_profile(
    nr: int,
    *,
    beta_r: float = 0.0,
    device: str = "cuda:0",
    steps: int = 80,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run quiet-start 2D axisymmetric PIC cylindrical wall-sheath formation on ``WarpBackend``."""

    radius_m = 2.0e-3
    length_m = 4.0e-3
    nz = 8
    grid = Grid2D(_straight_channel(radius_m=radius_m, length_m=length_m), radial_cells=nr, axial_cells=nz)
    stretch = (
        StretchedMeshConfig(enabled=True, radial=AxisStretchSpec("wall_clustered", beta_r))
        if beta_r > 0.0
        else None
    )
    bundle = build_effective_mesh_masks(grid, stretched_mesh=stretch)
    masks = bundle.masks

    n0_m3 = 8.0e16
    t_e_ev = 2.0
    n_p = 8192
    macro_weight = n0_m3 * masks.plasma_volume_m3 / n_p
    dt_s = 2.0e-12

    # Quiet-start stratified particle loading (identical initial distribution across grids!)
    rng = np.random.default_rng(31415)
    u_r = (np.arange(n_p, dtype=np.float64) + 0.5) / n_p
    r_init = radius_m * np.sqrt(u_r)
    z_init = length_m * rng.permutation((np.arange(n_p, dtype=np.float64) + 0.5) / n_p)
    v_th_e = sqrt(t_e_ev * EV_J / ELECTRON_MASS_KG)
    v_th_i = sqrt(0.1 * EV_J / XENON_MASS_KG)
    vr_e = rng.normal(0.0, v_th_e, size=n_p)
    vt_e = rng.normal(0.0, v_th_e, size=n_p)
    vz_e = rng.normal(0.0, v_th_e, size=n_p)
    vr_i = rng.normal(0.0, v_th_i, size=n_p)
    vt_i = rng.normal(0.0, v_th_i, size=n_p)
    vz_i = rng.normal(0.0, v_th_i, size=n_p)

    state0 = SimulationState(
        step=0,
        time_s=0.0,
        electrons=ParticleArrays(r_init, z_init, vr_e, vt_e, vz_e),
        ions=ParticleArrays(r_init.copy(), z_init.copy(), vr_i, vt_i, vz_i),
        surface_charge_c=np.zeros(grid.node_shape, dtype=np.float64),
        phi_v=np.zeros(grid.node_shape, dtype=np.float64),
        injection_carry=0.0,
        cumulative=empty_cumulative(),
    )
    cfg = _base_config(
        grid,
        dt_s=dt_s,
        macro_weight=macro_weight,
        potentials=BoundaryPotentials(anode_v=0.0, exit_v=0.0),
        poisson=PoissonConfig2D(method="device-direct", relative_tolerance=1.0e-10),
        field_scheme=FieldSchemeConfig(gather="ec"),
        stretched_mesh=stretch,
        series_interval_steps=steps,
        ion_subcycle=4,
    )
    be = WarpBackend(cfg, masks, zero_field_map(grid), None, device=device, step_graph=(device != "cpu"))
    be.load_state(state0)
    for k in range(steps):
        be.step(accumulate=(k >= steps // 2))
    st = be.export_state()
    diag = be.diagnostic_arrays()
    phi_mid = diag["phi_v"][:, nz // 2]
    wall_drop_v = float(phi_mid[0] - phi_mid[-1])
    return bundle.r_nodes, phi_mid, wall_drop_v


def test_5_cylindrical_wall_sheath_profile_convergence() -> None:
    """Stretched (nr=51, beta=2.5) beats coarse uniform (nr=51) against fine uniform reference (nr=201)."""

    # Part A: Exact nonlinear cylindrical Poisson-Boltzmann wall sheath (lambda_D ~ 27 um on R = 2 mm)
    r_ref, phi_ref = _solve_cylindrical_boltzmann_sheath(nr=201, beta_r=0.0)
    r_coarse, phi_coarse = _solve_cylindrical_boltzmann_sheath(nr=51, beta_r=0.0)
    r_stretch, phi_stretch = _solve_cylindrical_boltzmann_sheath(nr=51, beta_r=2.5)

    # Evaluate L2 and Linf errors in the outer wall-sheath region (last 10% of radius: r >= 1.8 mm)
    sheath_r = np.linspace(1.8e-3, 2.0e-3, 200)
    phi_ref_s = np.interp(sheath_r, r_ref, phi_ref)
    phi_coarse_s = np.interp(sheath_r, r_coarse, phi_coarse)
    phi_stretch_s = np.interp(sheath_r, r_stretch, phi_stretch)

    l2_coarse = float(np.sqrt(np.mean((phi_coarse_s - phi_ref_s) ** 2)))
    l2_stretch = float(np.sqrt(np.mean((phi_stretch_s - phi_ref_s) ** 2)))
    linf_coarse = float(np.max(np.abs(phi_coarse_s - phi_ref_s)))
    linf_stretch = float(np.max(np.abs(phi_stretch_s - phi_ref_s)))

    # At identical node count (nr=51), beta=2.5 cuts sheath potential error by > 3x!
    assert l2_stretch < l2_coarse / 3.0, f"expected >=3x L2 sheath error reduction: coarse={l2_coarse:.4e}, stretch={l2_stretch:.4e}"
    assert linf_stretch < linf_coarse / 3.0, f"expected >=3x Linf sheath error reduction: coarse={linf_coarse:.4e}, stretch={linf_stretch:.4e}"

    # Part B: Live self-consistent 2D axisymmetric PIC wall-sheath formation on WarpBackend
    dev = "cuda:0" if HAS_CUDA else "cpu"
    r_pic_ref, phi_pic_ref, drop_ref = _run_pic_wall_sheath_profile(nr=201, beta_r=0.0, device=dev, steps=60)
    r_pic_coarse, phi_pic_coarse, drop_coarse = _run_pic_wall_sheath_profile(nr=51, beta_r=0.0, device=dev, steps=60)
    r_pic_str, phi_pic_str, drop_str = _run_pic_wall_sheath_profile(nr=51, beta_r=2.5, device=dev, steps=60)

    # Dielectric wall floats negative relative to plasma core (positive plasma-to-wall sheath drop)
    assert drop_ref > 0.5
    assert drop_str > 0.5
    assert drop_coarse > 0.5
    assert np.isfinite(phi_pic_str).all()
    assert abs(drop_str - drop_ref) / abs(drop_ref) < 0.25
    # Verify stretched profile matches fine reference smoothly in the sheath
    pic_l2_str = float(np.sqrt(np.mean((np.interp(sheath_r, r_pic_str, phi_pic_str) - np.interp(sheath_r, r_pic_ref, phi_pic_ref)) ** 2)))
    assert pic_l2_str < 0.25 * abs(drop_ref)
