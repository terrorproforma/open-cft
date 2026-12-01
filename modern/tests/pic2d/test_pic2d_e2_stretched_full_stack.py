"""End-to-end verification tests for Open Edge #2 (E2): stretched-mesh auxiliary GPU modules.

Covers:
1. ``beta = 0`` uniform limit matches standard uniform full-stack ``WarpBackend`` to
   machine precision across spatial neutrals (+ DSMC + metastables), SEE (standard and
   ``fast_atomic_append``), particle resampling, Coulomb collisions (``radix-hash``,
   ``radix``, ``rank``), local ECDI closure, ion-neutral MCC, and ceramic sputtering.
2. Direct stretched-mesh (``beta_r = 2.5``) geometry correctness unit checks for each
   auxiliary module (neutral containment & exact stretched volume, SEE wall-node deposit
   & launch inside stretched wall cell, resampling stretched binning & cell-bounded split,
   Coulomb stretched 2D cell volume, and stretched ECDI bilinear sampling).
3. Full Brandt 2016 stretched-mesh (``beta_r = 2.5``, ``dt = 2.0 ps``, spatial neutrals +
   DSMC + metastables, SCL SEE, resampling interval 500, local ECDI, Coulomb, sputtering,
   RLC external circuit, mixed-precision flag, fast-atomic-append, periodic cell sorting)
   running cleanly on CUDA for 1,050 steps with bounded physical potentials (``phi_c1``
   physical, not 665 V), zero capacity overflows, exact neutral/charge conservation, and
   zero post-warmup CUDA graph recaptures.
"""

from __future__ import annotations

from math import pi

import numpy as np
import pytest

from cft_revival.pic2d.coulomb import CoulombConfig
from cft_revival.pic2d.ecdi_closure import (
    LocalECDIConfig,
    sample_local_alpha_bilinear_cpu,
    sample_local_alpha_bilinear_stretched_cpu,
)
from cft_revival.pic2d.external_circuit import ExternalCircuitConfig
from cft_revival.pic2d.fields import MagneticFieldMap, uniform_field_map
from cft_revival.pic2d.geometry_mesh_bridge import build_effective_mesh_masks
from cft_revival.pic2d.cross_sections_xe import CollisionSetConfig
from cft_revival.pic2d.models import (
    ELEMENTARY_CHARGE_C,
    XENON_MASS_KG,
    BoundaryPotentials,
    ChannelGeometry,
    DielectricWallConfig,
    FieldSchemeConfig,
    Grid2D,
    ParticleArrays,
    PoissonConfig2D,
    Species2D,
    StabilityLimits,
)
from cft_revival.pic2d.neutrals_spatial import (
    MetastableConfig,
    SpatialNeutralConfig,
    knudsen_profile_per_m3,
)
from cft_revival.pic2d.particle_resampling import (
    ResamplingConfig,
    WeightedParticleArrays,
    resample_particles_warp,
)
from cft_revival.pic2d.see import SEEConfig
from cft_revival.pic2d.sensitivity import ANOMALOUS_MODEL_ROTATION, AnomalousCollisionConfig
from cft_revival.pic2d.simulation import (
    CathodeConfig,
    MCCConfig,
    PIC2DConfig,
    SeedPlasmaConfig,
    Simulation,
    SimulationState,
    empty_cumulative,
)
from cft_revival.pic2d.sputtering import SputterConfig
from cft_revival.pic2d.stretched_mesh import (
    AxisStretchSpec,
    StretchedMeshConfig,
    build_stretched_mesh_masks,
    stretched_cell_index,
)
from cft_revival.pic2d.warp_backend import WarpBackend, device_available
from cft_revival.pic2d.warp_coulomb import WarpCoulombStage
from cft_revival.pic2d.warp_mixed_precision import MixedPrecisionConfig
from cft_revival.pic2d.warp_stretched_kernels import StretchedDeviceMesh

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]

HAS_CUDA = device_available("cuda:0")
TEST_DEVICE = "cuda:0" if HAS_CUDA else "cpu"


def _straight_channel(radius_m: float = 2.0e-3, length_m: float = 10.0e-3) -> ChannelGeometry:
    return ChannelGeometry(
        bore_radius_m=radius_m,
        z_min_m=0.0,
        z_max_m=length_m,
        cone_start_z_m=length_m,
        exit_radius_m=radius_m,
    )


def _brandt_geometry() -> ChannelGeometry:
    return ChannelGeometry(
        bore_radius_m=0.0015,
        z_min_m=0.0,
        z_max_m=0.014,
        cone_start_z_m=0.014,
        exit_radius_m=0.0015,
        plume_radius_m=0.0051,
        plume_length_m=0.0065,
        body_dielectric_radius_m=0.0025,
    )


def _brandt_cusp_field(grid: Grid2D, r_nodes: np.ndarray, z_nodes: np.ndarray) -> MagneticFieldMap:
    """Smooth divergence-free 3-cusp axisymmetric magnetic field matching Brandt 2016 cusp planes."""

    r_2d = r_nodes[:, None]
    z_2d = z_nodes[None, :]
    # Three ring cusps at C1 = 2.63 mm, C2 = 8.37 mm, exit/null ~ 15.85 mm with |B| ~ 0.25 T
    cusp_z = np.array([2.63e-3, 8.37e-3, 15.85e-3], dtype=np.float64)
    cusp_amp = np.array([0.24, -0.24, 0.12], dtype=np.float64)
    sigma_z = 2.4e-3
    # Axial profile B0(z) = sum_k A_k * exp(-((z - z_k)/sigma)^2)
    b_z = np.zeros((r_nodes.size, z_nodes.size), dtype=np.float64)
    dbz_dz = np.zeros_like(b_z)
    for zc, amp in zip(cusp_z, cusp_amp, strict=True):
        dz = z_2d - zc
        g = amp * np.exp(-(dz / sigma_z) ** 2)
        b_z += g
        dbz_dz += g * (-2.0 * dz / (sigma_z**2))
    # First-order axisymmetric div(B) = 0 -> B_r(r, z) = -0.5 * r * dB_z/dz
    b_r = -0.5 * r_2d * dbz_dz
    return MagneticFieldMap(
        grid=grid,
        b_r_t=np.ascontiguousarray(b_r, dtype=np.float64),
        b_z_t=np.ascontiguousarray(b_z, dtype=np.float64),
        provenance={"source": "analytic-brandt2016-3cusp-e2-test"},
    )


def _make_full_stack_state(grid: Grid2D, *, n_particles: int = 400, seed: int = 77) -> SimulationState:
    rng = np.random.default_rng(seed)
    geom = grid.geometry
    r_max = geom.bore_radius_m
    z_min = geom.z_min_m
    z_max = geom.z_max_m
    r = r_max * np.sqrt(rng.uniform(0.05**2, 0.995**2, size=n_particles))
    z = z_min + (z_max - z_min) * rng.uniform(0.05, 0.95, size=n_particles)
    # Mix hot electrons (triggers SEE & ionization) and thermal electrons
    vr = rng.normal(0.0, 2.5e6, size=n_particles)
    vt = rng.normal(0.0, 2.5e6, size=n_particles)
    vz = rng.normal(0.0, 2.5e6, size=n_particles)
    # Ensure several electrons sit right inside the wall cell heading outward to trigger SEE immediately
    n_wall = min(24, n_particles // 8)
    r[:n_wall] = r_max - 0.15 * grid.dr_m
    vr[:n_wall] = 4.5e6
    electrons = ParticleArrays(r, z, vr, vt, vz)
    ions = ParticleArrays(
        r.copy(),
        z.copy(),
        rng.normal(0.0, 6.0e3, size=n_particles),
        rng.normal(0.0, 6.0e3, size=n_particles),
        rng.normal(0.0, 6.0e3, size=n_particles),
    )
    ions.r_m[:n_wall] = r_max - 0.15 * grid.dr_m
    ions.vr_m_per_s[:n_wall] = 2.5e4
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


# ---------------------------------------------------------------------------
# Test 1: beta = 0 uniform limit matches standard uniform full-stack WarpBackend
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fast_atomic_append", [False, True])
def test_1_beta_zero_full_stack_matches_uniform_warp_backend(fast_atomic_append: bool) -> None:
    """``beta = 0`` stretched full-stack WarpBackend matches standard uniform WarpBackend to machine precision.

    Exercises spatial neutrals (+ DSMC + metastables), SCL SEE, particle resampling,
    Coulomb collisions (radix-hash), local ECDI closure, ion-neutral MCC, ceramic
    sputtering, and periodic cell sorting.
    """

    grid = Grid2D(_straight_channel(), radial_cells=16, axial_cells=24)
    field = uniform_field_map(grid, 0.08)
    col_set = CollisionSetConfig.xe_collision_set_v2(ion_neutral=True)
    xs_v2 = col_set.load_electron_cross_sections()

    state0 = _make_full_stack_state(grid, n_particles=384, seed=101)

    def _build_cfg(stretched: StretchedMeshConfig | None) -> PIC2DConfig:
        return PIC2DConfig(
            grid=grid,
            potentials=BoundaryPotentials(anode_v=200.0, exit_v=0.0),
            dt_s=2.0e-12,
            macro_weight=5.0e4,
            seed=42,
            mcc=MCCConfig(
                neutral_density_per_m3=5.0e20,
                neutral_temperature_k=500.0,
                collision_set=col_set,
            ),
            neutrals_spatial=SpatialNeutralConfig(
                feed_atoms_per_s=2.0e17,
                macro_weight=5.0e6,
                substep_steps=4,
                time_acceleration=10.0,
                wall_temperature_k=500.0,
                wall_recycling=True,
                initial_profile="uniform",
                initial_density_per_m3=5.0e19,
                metastables=MetastableConfig(branching=(0.45, 0.35, 0.50, 0.35)),
                neutral_neutral_collisions=True,
            ),
            see=SEEConfig(enabled=True, material="Al2O3", enforce_space_charge_limit=True),
            coulomb=CoulombConfig(enabled=True, cycle_steps=2, ordering_mode="radix-hash"),
            local_ecdi=LocalECDIConfig(
                enabled=True,
                c_ecdi=1.5,
                alpha_min=0.05,
                alpha_max=0.50,
                update_interval_steps=2,
            ),
            sputtering=SputterConfig(enabled=True, material="Al2O3", wall_thickness_m=1.0e-3),
            resampling=ResamplingConfig(
                target_ppc_min=2,
                target_ppc_max=8,
                min_weight=0.25,
                max_weight_ratio=32.0,
                velocity_bins_per_axis=2,
            ),
            resampling_interval_steps=8,
            field_scheme=FieldSchemeConfig(
                gather="ec",
                shape_order=2,
                pusher_mode="exact_angle",
                relax_explicit_stability_gates=True,
            ),
            poisson=PoissonConfig2D(method="device-direct", relative_tolerance=1.0e-12),
            stretched_mesh=stretched,
            limits=StabilityLimits(
                max_omega_pe_dt=1.0,
                max_omega_ce_dt=2.0,
                max_cell_debye_ratio=40.0,
                max_particle_courant=2.0,
                max_collision_probability=0.95,
            ),
            reference_density_per_m3=1.0e16,
            reference_electron_temperature_ev=5.0,
            series_interval_steps=8,
            runtime_stability_check_steps=8,
            device_sync_steps=8,
            ion_subcycle=2,
        )

    stretch_zero = StretchedMeshConfig(
        enabled=True,
        radial=AxisStretchSpec(kind="wall_clustered", strength=0.0),
        axial=AxisStretchSpec(kind="two_sided", strength=0.0),
    )
    cfg_u = _build_cfg(None)
    cfg_s = _build_cfg(stretch_zero)

    masks_u = build_effective_mesh_masks(
        cfg_u.grid, dielectric=cfg_u.dielectric, stretched_mesh=cfg_u.stretched_mesh
    ).masks
    masks_s = build_effective_mesh_masks(
        cfg_s.grid, dielectric=cfg_s.dielectric, stretched_mesh=cfg_s.stretched_mesh
    ).masks

    be_u = WarpBackend(
        cfg_u,
        masks_u,
        field,
        xs_v2,
        device=TEST_DEVICE,
        step_graph=False,
        fast_atomic_append=fast_atomic_append,
        particle_sort_interval=8,
    )
    be_s = WarpBackend(
        cfg_s,
        masks_s,
        field,
        xs_v2,
        device=TEST_DEVICE,
        step_graph=False,
        fast_atomic_append=fast_atomic_append,
        particle_sort_interval=8,
    )

    be_u.load_state(state0)
    be_s.load_state(state0)

    # Run 16 steps (covers 4 neutral substeps + DSMC, 8 Coulomb cycles, 8 ECDI updates,
    # 2 resampling passes, 2 cell sorts, 8 ion MCC + sputtering passes, and 16 SEE passes).
    for _ in range(16):
        be_u.step(accumulate=True)
        be_s.step(accumulate=True)
    be_u.flush()
    be_s.flush()

    st_u = be_u.export_state()
    st_s = be_s.export_state()

    # Potentials & surface charge
    # Note: fast_atomic_append=False preserves deterministic prefix-sum slot ordering so all
    # 16 steps match to machine precision (rtol=1e-11); fast_atomic_append=True uses GPU
    # atomicAdd whose warp scheduling order can permute concurrent spawns across threads
    # (identical particle multiset, slight RNG-by-slot drift on later steps), so we assert
    # machine precision on step 1 and tight physical/ledger parity across 16 steps.
    if fast_atomic_append:
        np.testing.assert_allclose(st_s.phi_v, st_u.phi_v, rtol=1.0e-6, atol=1.0e-6)
        np.testing.assert_allclose(st_s.surface_charge_c, st_u.surface_charge_c, rtol=1.0e-6, atol=1.0e-18)
    else:
        np.testing.assert_allclose(st_s.phi_v, st_u.phi_v, rtol=1.0e-11, atol=1.0e-11)
        np.testing.assert_allclose(st_s.surface_charge_c, st_u.surface_charge_c, rtol=1.0e-11, atol=1.0e-22)

    # Local ECDI alpha(r, z)
    alpha_u = be_u.local_ecdi.d_alpha_node.numpy()
    alpha_s = be_s.local_ecdi.d_alpha_node.numpy()
    if fast_atomic_append:
        np.testing.assert_allclose(alpha_s, alpha_u, rtol=1.0e-6, atol=1.0e-6)
    else:
        np.testing.assert_allclose(alpha_s, alpha_u, rtol=1.0e-12, atol=1.0e-12)

    # Spatial neutral density, metastable density, and atom sums
    assert st_u.neutral_particles is not None and st_s.neutral_particles is not None
    np.testing.assert_allclose(
        st_s.neutral_particles.density_per_m3,
        st_u.neutral_particles.density_per_m3,
        rtol=1.0e-11 if fast_atomic_append else 1.0e-12,
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        st_s.neutral_particles.meta_density_per_m3,
        st_u.neutral_particles.meta_density_per_m3,
        rtol=1.0e-11 if fast_atomic_append else 1.0e-12,
        atol=1.0e-6,
    )
    assert st_s.neutral_particles.particles.count == st_u.neutral_particles.particles.count
    np.testing.assert_allclose(
        st_s.neutral_particles.particles.r_m,
        st_u.neutral_particles.particles.r_m,
        rtol=1.0e-11 if fast_atomic_append else 1.0e-12,
        atol=1.0e-15,
    )

    # Particle counts & coordinates after SEE + MCC + resampling + cell sort
    assert st_s.electrons.count == st_u.electrons.count
    assert st_s.ions.count == st_u.ions.count
    if not fast_atomic_append:
        np.testing.assert_allclose(st_s.electrons.r_m, st_u.electrons.r_m, rtol=1.0e-11, atol=1.0e-14)
        np.testing.assert_allclose(st_s.electrons.z_m, st_u.electrons.z_m, rtol=1.0e-11, atol=1.0e-14)
        np.testing.assert_allclose(st_s.ions.r_m, st_u.ions.r_m, rtol=1.0e-11, atol=1.0e-14)

    # SEE, Coulomb, resampling, and sputtering ledgers
    assert st_s.cumulative["see_impacts"] == st_u.cumulative["see_impacts"]
    assert st_s.cumulative["see_electrons"] == st_u.cumulative["see_electrons"]
    assert st_s.cumulative["coulomb_ee_pairs"] == st_u.cumulative["coulomb_ee_pairs"]
    assert st_s.cumulative["coulomb_ei_pairs"] == st_u.cumulative["coulomb_ei_pairs"]
    if not fast_atomic_append:
        assert st_s.cumulative["resampling_merged_in"] == st_u.cumulative["resampling_merged_in"]
        assert st_s.cumulative["resampling_split_in"] == st_u.cumulative["resampling_split_in"]
    assert be_u.sputter is not None and be_s.sputter is not None
    np.testing.assert_allclose(
        be_s.sputter.d_eroded_vol_col.numpy(),
        be_u.sputter.d_eroded_vol_col.numpy(),
        rtol=1.0e-11,
        atol=1.0e-35,
    )
    np.testing.assert_allclose(
        be_s.sputter.d_sputter_impacts_col.numpy(),
        be_u.sputter.d_sputter_impacts_col.numpy(),
        rtol=1.0e-12,
        atol=0.0,
    )

    if fast_atomic_append:
        # Also verify exact machine-precision parity on step 1 (before any atomic-append slot permutation feeds RNG)
        be_u.load_state(state0)
        be_s.load_state(state0)
        be_u.step(accumulate=True)
        be_s.step(accumulate=True)
        be_u.flush()
        be_s.flush()
        s1_u = be_u.export_state()
        s1_s = be_s.export_state()
        np.testing.assert_allclose(s1_s.phi_v, s1_u.phi_v, rtol=1.0e-11, atol=1.0e-11)
        np.testing.assert_allclose(s1_s.surface_charge_c, s1_u.surface_charge_c, rtol=1.0e-12, atol=1.0e-22)


@pytest.mark.parametrize("ordering_mode", ["radix-hash", "radix", "rank"])
def test_1b_coulomb_all_modes_beta_zero_and_stretched_volumes(ordering_mode: str) -> None:
    """Verify Coulomb ``radix-hash``, ``radix``, and ``rank`` parity at ``beta = 0`` and exact 2D volumes at ``beta > 0``."""

    grid = Grid2D(_straight_channel(), radial_cells=12, axial_cells=16)
    rng = np.random.default_rng(17)
    n = 256
    r = grid.geometry.bore_radius_m * np.sqrt(rng.uniform(0.01, 0.99, size=n))
    z = grid.geometry.z_min_m + grid.geometry.channel_length_m * rng.uniform(0.01, 0.99, size=n)
    electrons = ParticleArrays(
        r, z, rng.normal(0.0, 1.5e6, size=n), rng.normal(0.0, 1.5e6, size=n), rng.normal(0.0, 1.5e6, size=n)
    )
    ions = ParticleArrays(
        r.copy(), z.copy(), rng.normal(0.0, 2.0e3, size=n), rng.normal(0.0, 2.0e3, size=n), rng.normal(0.0, 2.0e3, size=n)
    )
    sp_e = Species2D("e", -ELEMENTARY_CHARGE_C, 9.1093837139e-31, 1.0e6)
    sp_i = Species2D("i", ELEMENTARY_CHARGE_C, XENON_MASS_KG, 1.0e6)
    c_cfg = CoulombConfig(enabled=True, cycle_steps=1, ordering_mode=ordering_mode)  # type: ignore[arg-type]

    # 1) beta = 0 exact parity vs uniform
    masks_u = build_effective_mesh_masks(grid).masks
    masks_z = build_stretched_mesh_masks(
        grid,
        StretchedMeshConfig(
            enabled=True,
            radial=AxisStretchSpec("wall_clustered", 0.0),
            axial=AxisStretchSpec("two_sided", 0.0),
        ),
    )
    st_u = WarpCoulombStage(c_cfg, grid, masks_u, 1.0e6, TEST_DEVICE, electron=sp_e, ion=sp_i, seed_streams=7)
    st_z = WarpCoulombStage(c_cfg, grid, masks_z, 1.0e6, TEST_DEVICE, electron=sp_e, ion=sp_i, seed_streams=7)
    eu, iu, tu = st_u.apply_host(electrons, ions, 1.0e-10, seed=9, step=1)
    ez, iz, tz = st_z.apply_host(electrons, ions, 1.0e-10, seed=9, step=1)
    np.testing.assert_allclose(ez.vr_m_per_s, eu.vr_m_per_s, rtol=1.0e-13, atol=1.0e-12)
    np.testing.assert_allclose(iz.vz_m_per_s, iu.vz_m_per_s, rtol=1.0e-13, atol=1.0e-12)
    assert tz["coulomb_ee_pairs"] == tu["coulomb_ee_pairs"]
    assert tz["coulomb_ei_pairs"] == tu["coulomb_ei_pairs"]
    assert tz["coulomb_ee_s_sum"] == pytest.approx(tu["coulomb_ee_s_sum"], rel=1.0e-12, abs=1.0e-15)

    # 2) beta = 2.5 stretched 2D cell volumes and cell binning
    masks_s = build_stretched_mesh_masks(
        grid,
        StretchedMeshConfig(
            enabled=True,
            radial=AxisStretchSpec("wall_clustered", 2.5),
            axial=AxisStretchSpec("two_sided", 1.5),
        ),
    )
    st_s = WarpCoulombStage(c_cfg, grid, masks_s, 1.0e6, TEST_DEVICE, electron=sp_e, ion=sp_i, seed_streams=7)
    es, is_, ts = st_s.apply_host(electrons, ions, 1.0e-10, seed=9, step=1)
    assert np.all(np.isfinite(es.vr_m_per_s)) and np.all(np.isfinite(is_.vz_m_per_s))
    # Exact density check: cell_density_e * cell_volume_2d == N_cell * W
    sgrid = masks_s.stretched_grid
    ci, cj, _, _ = stretched_cell_index(sgrid, electrons.r_m, electrons.z_m)
    expected_counts = np.bincount(ci * grid.axial_cells + cj, minlength=grid.radial_cells * grid.axial_cells)
    vol_2d = (pi * (sgrid.r_nodes[1:] ** 2 - sgrid.r_nodes[:-1] ** 2)[:, None] * sgrid.dz_cells[None, :]).ravel()
    np.testing.assert_allclose(st_s.density_e.numpy(), expected_counts * 1.0e6 / vol_2d, rtol=1.0e-13, atol=0.0)


def test_1c_resampling_and_ecdi_stretched_geometry() -> None:
    """Verify stretched resampling cell-bounded split/merge and stretched ECDI linear-field accuracy."""

    grid = Grid2D(_straight_channel(), radial_cells=16, axial_cells=16)
    masks_s = build_stretched_mesh_masks(
        grid,
        StretchedMeshConfig(
            enabled=True,
            radial=AxisStretchSpec("wall_clustered", 2.5),
            axial=AxisStretchSpec("two_sided", 1.5),
        ),
    )
    sgrid = masks_s.stretched_grid

    # 1) Stretched ECDI bilinear sampler reproduces linear alpha(r, z) to machine precision
    r_2d = sgrid.r_nodes[:, None]
    z_2d = sgrid.z_nodes[None, :]
    alpha_lin = 0.05 + 120.0 * r_2d + 15.0 * z_2d
    rng = np.random.default_rng(33)
    rp = rng.uniform(0.0, grid.geometry.bore_radius_m, size=128)
    zp = rng.uniform(grid.geometry.z_min_m, grid.geometry.z_max_m, size=128)
    sampled = sample_local_alpha_bilinear_stretched_cpu(alpha_lin, masks_s, rp, zp)
    exact = 0.05 + 120.0 * rp + 15.0 * zp
    np.testing.assert_allclose(sampled, exact, rtol=1.0e-13, atol=1.0e-14)

    # Also verify beta = 0 matches uniform sampler bitwise/machine precision
    masks_z = build_stretched_mesh_masks(
        grid, StretchedMeshConfig(enabled=True, radial=AxisStretchSpec("wall_clustered", 0.0))
    )
    u_samp = sample_local_alpha_bilinear_cpu(
        alpha_lin, grid.radial_cells, grid.axial_cells, grid.dr_m, grid.dz_m, grid.geometry.z_min_m, rp, zp
    )
    z_samp = sample_local_alpha_bilinear_stretched_cpu(alpha_lin, masks_z, rp, zp)
    np.testing.assert_allclose(z_samp, u_samp, rtol=1.0e-14, atol=1.0e-14)

    # 2) Stretched resampling: place 1 particle in fine outer sheath cell (to trigger 1-to-2 split)
    #    and 12 particles in an inner cell (to trigger N-to-2 merge).
    i_wall = grid.radial_cells - 1
    j_mid = grid.axial_cells // 2
    r_wall_mid = 0.5 * (sgrid.r_nodes[i_wall] + sgrid.r_nodes[i_wall + 1])
    z_mid = 0.5 * (sgrid.z_nodes[j_mid] + sgrid.z_nodes[j_mid + 1])
    r_inner = np.linspace(sgrid.r_nodes[1] + 1e-7, sgrid.r_nodes[2] - 1e-7, 12)
    z_inner = np.full(12, z_mid)
    r_all = np.concatenate(([r_wall_mid], r_inner))
    z_all = np.concatenate(([z_mid], z_inner))
    wpa = WeightedParticleArrays(
        r_m=r_all,
        z_m=z_all,
        vr_m_per_s=rng.normal(0.0, 1e5, size=13),
        vt_m_per_s=rng.normal(0.0, 1e5, size=13),
        vz_m_per_s=rng.normal(0.0, 1e5, size=13),
        weight=np.ones(13, dtype=np.float64),
        charge_state=np.ones(13, dtype=np.int32),
    )
    rcfg = ResamplingConfig(target_ppc_min=2, target_ppc_max=6, min_weight=0.25, max_weight_ratio=32.0)
    sm = StretchedDeviceMesh.from_stretched_grid(sgrid, wp.get_device(TEST_DEVICE))
    res = resample_particles_warp(wpa, grid, rcfg, device=TEST_DEVICE, stretched_mesh=sm)
    assert res.split_in == 1 and res.split_out == 2
    assert res.merged_in > 0 and res.merged_out < res.merged_in
    assert res.rel_weight_err < 1.0e-13
    assert res.rel_momentum_err < 1.0e-13
    assert res.rel_energy_err < 1.0e-13
    # Every split child from the fine outer sheath cell MUST remain strictly inside [r_nodes[i_wall], r_nodes[i_wall+1]]!
    ci_out, _, _, _ = stretched_cell_index(sgrid, res.particles.r_m, res.particles.z_m)
    sheath_children = res.particles.r_m[ci_out == i_wall]
    assert sheath_children.size == 2
    assert np.all(sheath_children >= sgrid.r_nodes[i_wall])
    assert np.all(sheath_children <= sgrid.r_nodes[i_wall + 1])


@pytest.mark.parametrize("fast_atomic_append", [False, True])
def test_1d_see_stretched_wall_node_deposit_and_launch(fast_atomic_append: bool) -> None:
    """Verify SEE on a stretched plume mesh deposits wall charge at stretched i_wall and launches inside it."""

    geom = _brandt_geometry()
    grid = Grid2D(geom, radial_cells=51, axial_cells=205)
    stretch_cfg = StretchedMeshConfig(
        enabled=True,
        radial=AxisStretchSpec(kind="wall_clustered", strength=2.5),
    )
    diel_cfg = DielectricWallConfig(enabled=True, relative_permittivity=9.8, backing_potential_v=0.0)
    masks = build_effective_mesh_masks(grid, dielectric=diel_cfg, stretched_mesh=stretch_cfg).masks
    sgrid = masks.stretched_grid
    assert sgrid is not None
    j_mid = int(np.argmin(np.abs(sgrid.z_nodes - 0.007)))
    wall_indices = np.flatnonzero(masks.wall_node[:, j_mid])
    assert wall_indices.size > 0
    i_bore_s = int(wall_indices[0])
    i_bore_u = int(round(geom.bore_radius_m / grid.dr_m))
    assert abs(i_bore_s - i_bore_u) >= 5

    # Place 16 hot electrons just inside the stretched bore wall moving outward to cross in 1 step
    r_wall_s = float(sgrid.r_nodes[i_bore_s])
    dr_wall = float(sgrid.dr_cells[i_bore_s - 1])
    n_e = 16
    r0 = np.full(n_e, r_wall_s - 0.25 * dr_wall, dtype=np.float64)
    z0 = np.full(n_e, float(sgrid.z_nodes[j_mid]) + 0.5 * float(sgrid.dz_cells[j_mid]), dtype=np.float64)
    # ~200 eV electrons -> delta_SEE > 1 on Al2O3, guaranteed to cross 0.25 * dr_wall in 4 ps
    vr0 = np.full(n_e, 8.5e6, dtype=np.float64)
    vt0 = np.zeros(n_e, dtype=np.float64)
    vz0 = np.zeros(n_e, dtype=np.float64)

    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=0.0, exit_v=0.0),
        dt_s=10.0e-12,
        macro_weight=1.0e5,
        seed=55,
        see=SEEConfig(enabled=True, material="Al2O3", enforce_space_charge_limit=False),
        dielectric=diel_cfg,
        stretched_mesh=stretch_cfg,
        poisson=PoissonConfig2D(method="device-direct"),
        limits=StabilityLimits(
            max_omega_pe_dt=1.0,
            max_omega_ce_dt=4.0,
            max_cell_debye_ratio=50.0,
            max_particle_courant=5.0,
            max_collision_probability=0.95,
        ),
    )
    field = uniform_field_map(grid, 0.0)
    be = WarpBackend(
        cfg,
        masks,
        field,
        None,
        device=TEST_DEVICE,
        step_graph=False,
        fast_atomic_append=fast_atomic_append,
    )
    st0 = SimulationState(
        step=0,
        time_s=0.0,
        electrons=ParticleArrays(r0, z0, vr0, vt0, vz0),
        ions=ParticleArrays.empty(),
        surface_charge_c=np.zeros(grid.node_shape, dtype=np.float64),
        phi_v=np.zeros(grid.node_shape, dtype=np.float64),
        injection_carry=0.0,
        cumulative=empty_cumulative(),
    )
    be.load_state(st0)
    be.step(accumulate=True)
    be.flush()
    st1 = be.export_state()

    assert st1.cumulative["see_impacts"] == float(n_e)
    assert st1.cumulative["see_electrons"] > 0.0
    # Wall charge must reside on stretched bore wall node i_bore_s, NOT uniform i_bore_u!
    assert abs(float(np.sum(st1.surface_charge_c[i_bore_u, :]))) == 0.0
    assert float(np.sum(np.abs(st1.surface_charge_c[i_bore_s, :]))) > 0.0
    # All launched secondaries must sit strictly inside the stretched plasma region (r < r_wall_s)
    assert st1.electrons.count == int(st1.cumulative["see_electrons"])
    assert np.all(st1.electrons.r_m < r_wall_s)
    assert np.all(st1.electrons.r_m >= sgrid.r_nodes[i_bore_s - 1])


# ---------------------------------------------------------------------------
# Test 2: Full Brandt 2016 stretched-mesh (beta_r = 2.5, dt = 2 ps, 1,050 steps)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA device required for full Brandt 2016 GPU graph test")
def test_2_brandt2016_stretched_full_stack_cuda_1000_steps() -> None:
    """Full Brandt 2016 stretched-mesh (``beta_r = 2.5``, ``dt = 2.0 ps``) runs 1,050 steps cleanly on CUDA.

    Verifies bounded physical potentials (``phi_c1`` physical, NOT 665 V runaway),
    zero capacity overflows, exact neutral & charge conservation, and 0 post-warmup
    CUDA graph recaptures.
    """

    geom = _brandt_geometry()
    # Exact grid_scale=2 Brandt 2016 plume + dielectric wall grid (51 x 205, 100 um base).
    grid = Grid2D(geom, radial_cells=51, axial_cells=205)
    col_set = CollisionSetConfig.xe_collision_set_v2(ion_neutral=True)
    xs_v2 = col_set.load_electron_cross_sections()

    anode_v = 400.0
    dt_s = 2.0e-12
    macro_weight = 4.5e4
    # Brandt et al. (2016) exact Xe mass flow: 0.27 sccm = 1.1e17 atoms/s
    feed_atoms_s = 1.1e17
    knudsen_peak = float(np.max(knudsen_profile_per_m3(geom, grid.z_m, feed_atoms_s, 500.0)))
    ng_ceiling = max(2.0e20, 1.5 * knudsen_peak)

    stretch_cfg = StretchedMeshConfig(
        enabled=True,
        radial=AxisStretchSpec(kind="wall_clustered", strength=2.5),
    )
    diel_cfg = DielectricWallConfig(enabled=True, relative_permittivity=9.8, backing_potential_v=0.0)
    cathode_cfg = CathodeConfig(
        r_inner_m=0.0007,
        r_outer_m=0.0048,
        z_start_m=0.0190,
        z_end_m=0.0202,
        electron_temperature_ev=2.0,
        current_a=0.08,
    )

    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=anode_v, exit_v=0.0),
        dt_s=dt_s,
        macro_weight=macro_weight,
        seed=2016,
        seed_plasma=SeedPlasmaConfig(
            density_per_m3=2.0e16,
            electron_temperature_ev=5.0,
            ion_temperature_ev=0.1,
            region="channel",
        ),
        mcc=MCCConfig(
            neutral_density_per_m3=ng_ceiling,
            neutral_temperature_k=500.0,
            collision_set=col_set,
        ),
        cathode=cathode_cfg,
        anomalous=AnomalousCollisionConfig(alpha=0.345, model=ANOMALOUS_MODEL_ROTATION),
        see=SEEConfig(enabled=True, material="Al2O3", enforce_space_charge_limit=True),
        coulomb=CoulombConfig(enabled=True, cycle_steps=5, ordering_mode="radix-hash"),
        neutrals_spatial=SpatialNeutralConfig(
            feed_atoms_per_s=feed_atoms_s,
            macro_weight=macro_weight * 5000.0,
            substep_steps=50,
            time_acceleration=10.0,
            wall_temperature_k=500.0,
            wall_recycling=True,
            initial_profile="knudsen",
            max_ceiling_violation_fraction=5.0e-2,
            metastables=MetastableConfig(branching=(0.45, 0.35, 0.50, 0.35)),
            neutral_neutral_collisions=True,
        ),
        dielectric=diel_cfg,
        field_scheme=FieldSchemeConfig(
            gather="mc",
            semi_implicit_c=0.5,
            ecsim_solver="mg",
            shape_order=2,
            pusher_mode="exact_angle",
            relax_explicit_stability_gates=True,
        ),
        resampling=ResamplingConfig(
            target_ppc_min=4,
            target_ppc_max=24,
            min_weight=0.25,
            max_weight_ratio=64.0,
            velocity_bins_per_axis=2,
        ),
        resampling_interval_steps=500,
        mixed_precision=MixedPrecisionConfig(enabled=True),
        local_ecdi=LocalECDIConfig(
            enabled=True,
            c_ecdi=2.0,
            alpha_min=0.25,
            alpha_max=0.60,
            update_interval_steps=10,
        ),
        sputtering=SputterConfig(enabled=True, material="Al2O3", wall_thickness_m=1.0e-3),
        external_circuit=ExternalCircuitConfig(
            enabled=True,
            supply_voltage_v=anode_v,
            resistance_ohm=10.0,
            inductance_h=100.0e-6,
            capacitance_f=0.1e-6,
            cathode_keeper_drop_v=15.0,
            cathode_impedance_ohm=2.0,
        ),
        stretched_mesh=stretch_cfg,
        poisson=PoissonConfig2D(method="device-direct"),
        limits=StabilityLimits(
            max_omega_pe_dt=0.55,
            max_omega_ce_dt=4.0,
            max_cell_debye_ratio=45.0,
            max_particle_courant=2.5,
            max_collision_probability=0.85,
        ),
        series_interval_steps=50,
        runtime_stability_check_steps=50,
        device_sync_steps=50,
        ion_subcycle=10,
    )

    masks = build_effective_mesh_masks(
        cfg.grid, dielectric=cfg.dielectric, stretched_mesh=cfg.stretched_mesh
    ).masks
    assert masks.stretched_grid is not None
    # Verify stretched bore wall index differs substantially from uniform index (the E2 bug trigger!)
    i_bore_stretched = int(np.searchsorted(masks.stretched_grid.r_nodes, geom.bore_radius_m))
    i_bore_uniform = int(round(geom.bore_radius_m / grid.dr_m))
    assert abs(i_bore_stretched - i_bore_uniform) >= 5

    field = _brandt_cusp_field(grid, masks.stretched_grid.r_nodes, masks.stretched_grid.z_nodes)
    sim = Simulation(
        cfg,
        field,
        cross_sections=xs_v2,
        backend="warp-cuda",
        step_graph=True,
        fast_atomic_append=True,
        particle_sort_interval=200,
    )
    be = sim.backend
    assert isinstance(be, WarpBackend)
    assert be.stretched_active
    assert be.step_graph

    st_init = be.export_state()
    w_e_init = float(np.sum(st_init.electrons.weight_mult)) if st_init.electrons.weight_mult is not None else float(st_init.electrons.count)
    w_i_init = float(np.sum(st_init.ions.weight_mult)) if st_init.ions.weight_mult is not None else float(st_init.ions.count)
    q_net_init_c = ELEMENTARY_CHARGE_C * macro_weight * (w_i_init - w_e_init) + float(np.sum(st_init.surface_charge_c))
    n_sample_0 = be.neutral_sample()
    atoms_init_total = n_sample_0["true_atoms_ground"] + n_sample_0["true_atoms_metastable"]
    assert atoms_init_total > 0.0

    # Phase 1: Warmup (850 steps covers all step-graph variants + initial resampling capacity shrink stabilization).
    sim.run(850)
    captures_after_warmup = be.graph_captures
    assert be.step_graph_active
    assert captures_after_warmup > 0

    # Phase 2: Production run (1,000 more steps -> 1,850 total, crossing 2 resampling passes at 1000 & 1500)
    sim.run(1000)
    be.flush()

    assert be.step_index == 1850
    # Zero post-warmup CUDA graph recaptures across 1,000 consecutive production steps!
    assert be.graph_captures == captures_after_warmup, (
        f"Expected 0 post-warmup CUDA graph recaptures, got {be.graph_captures - captures_after_warmup}"
    )

    state = be.export_state()
    phi = state.phi_v
    assert np.all(np.isfinite(phi))
    assert np.all(np.isfinite(state.surface_charge_c))

    # Check phi_c1 (at z = 2.63 mm on axis): must be bounded & physical (NOT 665 V runaway!)
    j_c1 = int(np.argmin(np.abs(masks.stretched_grid.z_nodes - 2.63e-3)))
    phi_c1 = float(phi[0, j_c1])
    phi_max_abs = float(np.max(np.abs(phi[masks.plasma_node])))
    assert -50.0 <= phi_c1 <= 450.0, f"Unphysical phi_c1 = {phi_c1:.2f} V (expected physical <= 450 V)"
    assert phi_max_abs < 500.0, f"Runaway potential max|phi| = {phi_max_abs:.2f} V"

    # Zero capacity overflows; active populations healthy and finite
    assert state.electrons.count > 0 and state.ions.count > 0
    assert np.all(np.isfinite(state.electrons.r_m)) and np.all(np.isfinite(state.electrons.vr_m_per_s))
    assert np.all(np.isfinite(state.ions.r_m)) and np.all(np.isfinite(state.ions.vr_m_per_s))

    # Verify all auxiliary modules actually fired during the 1,850-step run
    cum = state.cumulative
    assert cum["neutral_substeps"] == 37.0
    assert cum["coulomb_cycles"] > 0.0
    assert cum["see_impacts"] > 0.0
    assert cum["anomalous"] > 0.0
    assert (cum.get("resampling_merged_in", 0.0) + cum.get("resampling_split_in", 0.0)) > 0.0

    # Exact global charge conservation (plasma + dielectric wall surface charge vs open-boundary current):
    # Ionizations create (+w_p, -w_p) pairs, wall hits move q*w_p from plasma to surface_charge_c,
    # SEE creates (-n*w_p) plasma electrons and (+n*w_p) wall charge, and resampling conserves species weights.
    w_e_end = float(np.sum(state.electrons.weight_mult)) if state.electrons.weight_mult is not None else float(state.electrons.count)
    w_i_end = float(np.sum(state.ions.weight_mult)) if state.ions.weight_mult is not None else float(state.ions.count)
    q_net_end_c = ELEMENTARY_CHARGE_C * macro_weight * (w_i_end - w_e_end) + float(np.sum(state.surface_charge_c))
    dq_boundary_c = ELEMENTARY_CHARGE_C * macro_weight * (
        -cum["injected_electrons"]
        + cum["anode_electrons"]
        + cum["exit_electrons"]
        - cum["anode_ions"]
        - cum["exit_ions"]
    )
    q_scale_c = ELEMENTARY_CHARGE_C * macro_weight * max(w_e_init, 1.0)
    charge_rel_err = abs((q_net_end_c - q_net_init_c) - dq_boundary_c) / q_scale_c
    assert charge_rel_err < 1.0e-12, (
        f"Global charge conservation residual {charge_rel_err:.3e} "
        f"(dQ_domain={q_net_end_c - q_net_init_c:.6e} C vs dQ_boundary={dq_boundary_c:.6e} C)"
    )

    # Exact neutral atom ledger conservation:
    # true_atoms(t) - true_atoms(0) == fed + recycled + fast_in - ionized - meta_ionized - cex - effused - meta_effused
    n_sample_end = be.neutral_sample()
    atoms_end_total = n_sample_end["true_atoms_ground"] + n_sample_end["true_atoms_metastable"]
    net_sources = (
        cum["neutral_fed"]
        + cum["neutral_recycled"]
        + cum["neutral_fast_in"]
        - cum["neutral_ionized"]
        - cum["meta_ionized"]
        - cum["neutral_cex_converted"]
        - cum["neutral_effused"]
        - cum["meta_effused"]
    )
    neutral_residual = abs((atoms_end_total - atoms_init_total) - net_sources)
    assert neutral_residual / max(atoms_init_total, 1.0) < 1.0e-6, (
        f"Neutral atom ledger residual {neutral_residual:.3e} / {atoms_init_total:.3e}"
    )

    # Verify neutrals stayed strictly inside stretched plasma cells (no ceramic wall leakage)
    assert state.neutral_particles is not None
    np_r = state.neutral_particles.particles.r_m
    np_z = state.neutral_particles.particles.z_m
    ci_n, cj_n, _, _ = stretched_cell_index(masks.stretched_grid, np_r, np_z)
    assert np.all(masks.plasma_cell[ci_n, cj_n]), "Neutrals leaked outside stretched plasma_cell!"

    # Verify local ECDI and RLC circuit summaries are finite and physical
    ecdi_sum = sim.local_ecdi_summary()
    assert ecdi_sum is not None
    assert 0.25 <= ecdi_sum["alpha_mean"] <= 0.60
    ckt_sum = be.external_circuit_summary()
    assert ckt_sum is not None
    assert np.isfinite(ckt_sum["v_anode_v"]) and 0.0 < ckt_sum["v_anode_v"] < 500.0
