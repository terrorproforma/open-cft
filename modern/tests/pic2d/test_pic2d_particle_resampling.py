"""Verification tests for conservative phase-space particle merging & splitting.

Covers:
* ``WeightedParticleArrays`` validation and roundtrip conversion with ``ParticleArrays``;
* ``ResamplingConfig`` validation and ``to_dict()`` serialization;
* exact machine-precision conservation of weight, 3D momentum, kinetic energy, and
  center-of-mass position for ``merge_cluster_n_to_2`` (``N = 3, 10, 50``, isotropic,
  anisotropic, fast-drifting, and degenerate clusters) and multi-cell 2D plasmas;
* exact 3x3 symmetric Jacobi principal variance direction alignment;
* conservative 1-to-2 splitting in sparse cells (``split_sparse_cells``) with cell-bounded
  symmetric position jitter;
* 100x density-gradient plasma (500 PPC dense core vs. 4 PPC sparse plume) verifying core
  PPC reduction, plume PPC increase toward ``target_ppc_min``, Maxwellian temperature
  preservation (``< 3%``), and ``< 1e-12`` invariant conservation;
* multi-species ``charge_state`` isolation (``Xe+``, ``Xe2+``, ``Xe3+`` never merged across
  charge states);
* ``max_weight_ratio`` enforcement and ``velocity_bins_per_axis`` variants (1, 2, 3);
* exact parity between ``resample_particles_cpu`` and ``resample_particles_warp`` on Warp
  CPU, plus a guarded CUDA parity test.
"""

from __future__ import annotations

import numpy as np
import pytest

from cft_revival.pic2d.mesh import cell_index
from cft_revival.pic2d.models import (
    ELECTRON_MASS_KG,
    EV_J,
    ChannelGeometry,
    Grid2D,
    ParticleArrays,
    PIC2DValidationError,
)
from cft_revival.pic2d.particle_resampling import (
    ResamplingConfig,
    WeightedParticleArrays,
    _jacobi_principal_direction_cpu,
    merge_cluster_n_to_2,
    resample_particles_cpu,
    resample_particles_warp,
    split_sparse_cells,
)
from cft_revival.pic2d.warp_backend import device_available

try:
    import warp as wp
except ImportError:  # pragma: no cover - optional dependency
    wp = None  # type: ignore[assignment]


def _make_grid(nr: int = 8, nz: int = 16) -> Grid2D:
    geom = ChannelGeometry(
        bore_radius_m=2.0e-3,
        z_min_m=0.0,
        z_max_m=8.0e-3,
        cone_start_z_m=8.0e-3,
        exit_radius_m=2.0e-3,
    )
    return Grid2D(geom, radial_cells=nr, axial_cells=nz)


def _cell_moments(
    particles: WeightedParticleArrays,
) -> tuple[float, np.ndarray, float, np.ndarray]:
    """Return ``(W_tot, P_vec, E_sum, W_x_cm)``."""

    w = particles.weight
    w_tot = float(np.sum(w))
    p_vec = np.array(
        [
            float(np.sum(w * particles.vr_m_per_s)),
            float(np.sum(w * particles.vt_m_per_s)),
            float(np.sum(w * particles.vz_m_per_s)),
        ],
        dtype=np.float64,
    )
    e_sum = float(np.sum(w * particles.speed_squared()))
    cm = np.array(
        [
            float(np.sum(w * particles.r_m)) / w_tot if w_tot > 0.0 else 0.0,
            float(np.sum(w * particles.z_m)) / w_tot if w_tot > 0.0 else 0.0,
        ],
        dtype=np.float64,
    )
    return w_tot, p_vec, e_sum, cm


def _assert_exact_conservation(
    before: WeightedParticleArrays,
    after: WeightedParticleArrays,
    *,
    w_tol: float = 1.0e-14,
    p_tol: float = 1.0e-13,
    e_tol: float = 1.0e-13,
    cm_tol: float = 1.0e-14,
) -> None:
    w0, p0, e0, cm0 = _cell_moments(before)
    w1, p1, e1, cm1 = _cell_moments(after)

    rel_w = abs(w1 - w0) / max(w0, 1.0e-300)
    assert rel_w < w_tol, f"weight rel err {rel_w} >= {w_tol}"

    p_scale = float(np.sum(before.weight * np.sqrt(before.speed_squared())))
    if p_scale > 0.0:
        for axis, label in enumerate(("pr", "pt", "pz")):
            rel_axis = abs(p1[axis] - p0[axis]) / p_scale
            assert rel_axis < p_tol, f"{label} rel err {rel_axis} >= {p_tol}"
        assert float(np.linalg.norm(p1 - p0)) / p_scale < p_tol
    else:
        assert float(np.linalg.norm(p1 - p0)) == 0.0

    if e0 > 0.0:
        rel_e = abs(e1 - e0) / e0
        assert rel_e < e_tol, f"energy rel err {rel_e} >= {e_tol}"
    else:
        assert e1 == 0.0

    cm_scale = max(float(np.linalg.norm(cm0)), 1.0e-6)
    rel_cm = float(np.linalg.norm(cm1 - cm0)) / cm_scale
    assert rel_cm < cm_tol, f"CM rel err {rel_cm} >= {cm_tol}"


def _electron_temperature_ev(particles: WeightedParticleArrays) -> tuple[float, np.ndarray]:
    """Return weighted isotropic ``T_e`` [eV] and directional ``(T_r, T_t, T_z)`` [eV]."""

    w = particles.weight
    w_tot = float(np.sum(w))
    vr_m = float(np.sum(w * particles.vr_m_per_s)) / w_tot
    vt_m = float(np.sum(w * particles.vt_m_per_s)) / w_tot
    vz_m = float(np.sum(w * particles.vz_m_per_s)) / w_tot
    var_r = float(np.sum(w * (particles.vr_m_per_s - vr_m) ** 2)) / w_tot
    var_t = float(np.sum(w * (particles.vt_m_per_s - vt_m) ** 2)) / w_tot
    var_z = float(np.sum(w * (particles.vz_m_per_s - vz_m) ** 2)) / w_tot
    t_dir = np.array([var_r, var_t, var_z], dtype=np.float64) * ELECTRON_MASS_KG / EV_J
    t_iso = float(np.mean(t_dir))
    return t_iso, t_dir


# --------------------------------------------------------------------------- data contracts


def test_weighted_particle_arrays_validation_and_roundtrip() -> None:
    base = ParticleArrays(
        r_m=np.array([1.0e-4, 2.0e-4, 3.0e-4]),
        z_m=np.array([1.0e-3, 2.0e-3, 3.0e-3]),
        vr_m_per_s=np.array([10.0, -20.0, 30.0]),
        vt_m_per_s=np.array([5.0, 15.0, -25.0]),
        vz_m_per_s=np.array([100.0, 200.0, 300.0]),
        charge_state=np.array([1, 2, 3], dtype=np.int32),
    )
    wp_scalar = WeightedParticleArrays.from_particle_arrays(base, weight=2.5e6)
    assert wp_scalar.count == 3
    assert np.allclose(wp_scalar.weight, 2.5e6)
    assert wp_scalar.charge_state is not None
    assert wp_scalar.charge_state.tolist() == [1, 2, 3]
    assert wp_scalar.total_weight == pytest.approx(7.5e6)

    roundtrip = wp_scalar.to_particle_arrays()
    assert np.array_equal(roundtrip.r_m, base.r_m)
    assert np.array_equal(roundtrip.z_m, base.z_m)
    assert np.array_equal(roundtrip.vr_m_per_s, base.vr_m_per_s)
    assert roundtrip.charge_state is not None
    assert np.array_equal(roundtrip.charge_state, base.charge_state)

    wp_arr = WeightedParticleArrays.from_particle_arrays(base, weight=np.array([1.0, 2.0, 3.0]))
    assert wp_arr.select(np.array([True, False, True])).weight.tolist() == [1.0, 3.0]
    combined = wp_arr.append(wp_scalar)
    assert combined.count == 6

    # Default charge_state = ones when omitted
    plain = ParticleArrays(
        r_m=np.array([1.0e-4]),
        z_m=np.array([1.0e-3]),
        vr_m_per_s=np.array([0.0]),
        vt_m_per_s=np.array([0.0]),
        vz_m_per_s=np.array([0.0]),
    )
    wp_plain = WeightedParticleArrays.from_particle_arrays(plain, weight=10.0)
    assert wp_plain.charge_state is not None
    assert wp_plain.charge_state.tolist() == [1]

    # Validation failures
    with pytest.raises(PIC2DValidationError):
        WeightedParticleArrays(
            np.array([1.0e-4]), np.array([1.0e-3]),
            np.zeros(1), np.zeros(1), np.zeros(1),
            weight=np.array([0.0]),
        )
    with pytest.raises(PIC2DValidationError):
        WeightedParticleArrays(
            np.array([-1.0e-4]), np.array([1.0e-3]),
            np.zeros(1), np.zeros(1), np.zeros(1),
            weight=np.array([1.0]),
        )
    with pytest.raises(PIC2DValidationError):
        WeightedParticleArrays(
            np.array([1.0e-4]), np.array([1.0e-3]),
            np.zeros(1), np.zeros(1), np.zeros(1),
            weight=np.array([1.0]),
            charge_state=np.array([0], dtype=np.int32),
        )
    with pytest.raises(PIC2DValidationError):
        WeightedParticleArrays(
            np.array([1.0e-4, 2.0e-4]), np.array([1.0e-3]),
            np.zeros(1), np.zeros(1), np.zeros(1),
            weight=np.array([1.0]),
        )


def test_resampling_config_validation_and_to_dict() -> None:
    cfg = ResamplingConfig()
    assert cfg.to_dict() == {
        "target_ppc_min": 16,
        "target_ppc_max": 128,
        "min_weight": 1.0,
        "max_weight_ratio": 100.0,
        "velocity_bins_per_axis": 2,
        "split_position_jitter_frac": 0.05,
    }
    with pytest.raises(PIC2DValidationError):
        ResamplingConfig(target_ppc_min=200, target_ppc_max=100)
    with pytest.raises(PIC2DValidationError):
        ResamplingConfig(target_ppc_min=0, target_ppc_max=1)
    with pytest.raises(PIC2DValidationError):
        ResamplingConfig(min_weight=0.0)
    with pytest.raises(PIC2DValidationError):
        ResamplingConfig(max_weight_ratio=0.5)
    with pytest.raises(PIC2DValidationError):
        ResamplingConfig(velocity_bins_per_axis=0)
    with pytest.raises(PIC2DValidationError):
        ResamplingConfig(split_position_jitter_frac=0.6)


# --------------------------------------------------------------------------- exact N-to-2 merger


@pytest.mark.parametrize("n_cluster", [3, 10, 50])
def test_merge_cluster_n_to_2_exact_conservation(n_cluster: int) -> None:
    """Random 3D velocity clusters conserve W, (p_r, p_t, p_z), KE, and (r_cm, z_cm) to machine precision."""

    gen = np.random.default_rng(1000 + n_cluster)
    for trial in range(10):
        # Mix isotropic, anisotropic, and fast-drifting clusters across trials
        drift = np.array([0.0, 0.0, 0.0]) if trial % 2 == 0 else np.array([1.0e5, -2.0e5, 3.0e6])
        scale = np.array([1.0e6, 2.0e5, 5.0e4]) if trial % 3 == 0 else np.array([5.0e5, 5.0e5, 5.0e5])
        v = drift[None, :] + gen.normal(0.0, 1.0, size=(n_cluster, 3)) * scale[None, :]
        r = 0.5e-3 + gen.uniform(0.0, 0.25e-3, size=n_cluster)
        z = 2.0e-3 + gen.uniform(0.0, 0.5e-3, size=n_cluster)
        w = gen.uniform(0.2, 5.0, size=n_cluster) * 1.0e6
        q = np.full(n_cluster, 1 + (trial % 3), dtype=np.int32)

        cluster = WeightedParticleArrays(r, z, v[:, 0], v[:, 1], v[:, 2], w, q)
        merged = merge_cluster_n_to_2(cluster)

        assert merged.count == 2
        assert merged.charge_state is not None
        assert np.all(merged.charge_state == q[0])
        assert merged.weight[0] == pytest.approx(merged.weight[1], rel=0.0, abs=0.0)
        assert merged.r_m[0] == merged.r_m[1]
        assert merged.z_m[0] == merged.z_m[1]
        # Convex combination guarantees center-of-mass stays inside the cluster bounding box
        assert float(np.min(r)) <= merged.r_m[0] <= float(np.max(r))
        assert float(np.min(z)) <= merged.z_m[0] <= float(np.max(z))

        _assert_exact_conservation(cluster, merged, w_tol=1e-14, p_tol=1e-13, e_tol=1e-13, cm_tol=1e-14)


def test_merge_cluster_n_to_2_degenerate_and_validation() -> None:
    # Identical velocities (dv2 == 0): emits two identical particles at v_cm
    same = WeightedParticleArrays(
        r_m=np.array([1.0e-4, 2.0e-4, 3.0e-4]),
        z_m=np.array([1.0e-3, 1.2e-3, 1.4e-3]),
        vr_m_per_s=np.full(3, 1234.5),
        vt_m_per_s=np.full(3, -678.9),
        vz_m_per_s=np.full(3, 5555.0),
        weight=np.array([1.0, 2.0, 3.0]),
    )
    out = merge_cluster_n_to_2(same)
    assert out.count == 2
    _assert_exact_conservation(same, out, w_tol=1e-15, p_tol=1e-15, e_tol=1e-15, cm_tol=1e-15)
    assert np.allclose(out.vr_m_per_s, 1234.5)

    # Perfectly isotropic velocity covariance triggers (v_0 - v_cm)/|v_0 - v_cm| fallback
    iso_v = np.array(
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]
    ) * 1.0e5
    iso = WeightedParticleArrays(
        r_m=np.full(6, 1.0e-3),
        z_m=np.full(6, 2.0e-3),
        vr_m_per_s=iso_v[:, 0],
        vt_m_per_s=iso_v[:, 1],
        vz_m_per_s=iso_v[:, 2],
        weight=np.ones(6),
    )
    iso_out = merge_cluster_n_to_2(iso)
    _assert_exact_conservation(iso, iso_out, w_tol=1e-15, p_tol=1e-15, e_tol=1e-15, cm_tol=1e-15)

    # Validation: N < 3 or mixed charge_state rejected
    with pytest.raises(PIC2DValidationError):
        merge_cluster_n_to_2(same.select(np.array([True, True, False])))
    mixed_q = WeightedParticleArrays(
        same.r_m, same.z_m, same.vr_m_per_s, same.vt_m_per_s, same.vz_m_per_s,
        same.weight, np.array([1, 2, 1], dtype=np.int32),
    )
    with pytest.raises(PIC2DValidationError):
        merge_cluster_n_to_2(mixed_q)


def test_jacobi_principal_direction_matches_numpy_eigh() -> None:
    gen = np.random.default_rng(42)
    for _ in range(25):
        m = gen.normal(0.0, 1.0, size=(3, 3))
        # Ensure non-degenerate top eigenvalue
        cov = m @ m.T + np.diag([5.0, 1.0, 0.2])
        evals, evecs = np.linalg.eigh(cov)
        expected = evecs[:, int(np.argmax(evals))]
        u = np.array(
            _jacobi_principal_direction_cpu(
                cov[0, 0], cov[1, 1], cov[2, 2], cov[0, 1], cov[0, 2], cov[1, 2],
                np.array([1.0]), np.array([0.0]), np.array([0.0]),
            )
        )
        assert abs(float(np.dot(u, expected))) == pytest.approx(1.0, rel=1e-13, abs=1e-13)


# --------------------------------------------------------------------------- conservative 1-to-2 splitter


def test_split_sparse_cells_conservation_and_bounds() -> None:
    grid = _make_grid(nr=4, nz=4)
    dr, dz = grid.dr_m, grid.dz_m
    # Cell (0, 0): 4 sparse particles near axis and boundary, varying weights (one below 2*min_weight)
    # Cell (2, 2): 20 in-range particles (should not split when target_ppc_min=16)
    r_sparse = np.array([0.0, 0.01 * dr, 0.5 * dr, 0.99 * dr])
    z_sparse = np.array([0.01 * dz, 0.5 * dz, 0.5 * dz, 0.99 * dz])
    w_sparse = np.array([1.5, 4.0, 10.0, 20.0])  # min_weight=1.0 -> 1.5 is ineligible (< 2.0)
    vr_sparse = np.array([1.0e5, -2.0e5, 3.0e5, -4.0e5])
    vt_sparse = np.array([2.0e5, 1.0e5, -1.0e5, 0.5e5])
    vz_sparse = np.array([5.0e5, 6.0e5, 7.0e5, 8.0e5])

    gen = np.random.default_rng(7)
    n_ok = 20
    r_ok = (2.0 + gen.uniform(0.1, 0.9, size=n_ok)) * dr
    z_ok = (2.0 + gen.uniform(0.1, 0.9, size=n_ok)) * dz
    w_ok = np.full(n_ok, 10.0)
    vr_ok = gen.normal(0.0, 1.0e5, size=n_ok)
    vt_ok = gen.normal(0.0, 1.0e5, size=n_ok)
    vz_ok = gen.normal(0.0, 1.0e5, size=n_ok)

    particles = WeightedParticleArrays(
        np.concatenate((r_sparse, r_ok)),
        np.concatenate((z_sparse, z_ok)),
        np.concatenate((vr_sparse, vr_ok)),
        np.concatenate((vt_sparse, vt_ok)),
        np.concatenate((vz_sparse, vz_ok)),
        np.concatenate((w_sparse, w_ok)),
    )
    cfg = ResamplingConfig(target_ppc_min=16, target_ppc_max=64, min_weight=1.0, split_position_jitter_frac=0.1)
    res = split_sparse_cells(particles, grid, cfg)

    # Exactly 3 eligible particles in cell (0,0) split -> 3 -> 6; 1 ineligible kept; 20 in cell (2,2) kept
    assert res.split_in == 3
    assert res.split_out == 6
    assert res.merged_in == 0
    assert res.merged_out == 0
    assert res.particles.count == 4 + 3 + n_ok
    assert res.rel_weight_err < 1e-14
    assert res.rel_momentum_err < 1e-13
    assert res.rel_energy_err < 1e-13
    _assert_exact_conservation(particles, res.particles, w_tol=1e-14, p_tol=1e-13, e_tol=1e-13, cm_tol=1e-14)

    # Every child stayed strictly in its parent cell and non-negative radius
    ci_out, cj_out, _, _ = cell_index(grid, res.particles.r_m, res.particles.z_m)
    cell_00 = (ci_out == 0) & (cj_out == 0)
    cell_22 = (ci_out == 2) & (cj_out == 2)
    assert int(np.count_nonzero(cell_00)) == 7
    assert int(np.count_nonzero(cell_22)) == n_ok
    assert np.all(res.particles.r_m >= 0.0)
    assert np.all(res.particles.weight >= cfg.min_weight)
    # Per-cell CM exact conservation despite jitter
    _assert_exact_conservation(
        WeightedParticleArrays(r_sparse, z_sparse, vr_sparse, vt_sparse, vz_sparse, w_sparse),
        res.particles.select(cell_00),
        w_tol=1e-14, p_tol=1e-13, e_tol=1e-13, cm_tol=1e-14,
    )


# --------------------------------------------------------------------------- multi-cell 2D plasma & density gradient


def test_multicell_2d_plasma_exact_per_cell_conservation() -> None:
    grid = _make_grid(nr=4, nz=6)
    dr, dz = grid.dr_m, grid.dz_m
    gen = np.random.default_rng(2026)

    parts: list[WeightedParticleArrays] = []
    # Mix sparse (5), in-range (30), and overcrowded (220) cells across the 2D mesh
    cell_counts = {(0, 0): 5, (1, 2): 30, (2, 4): 220, (3, 5): 180, (0, 5): 3}
    for (ci, cj), n in cell_counts.items():
        r = (ci + gen.uniform(0.05, 0.95, size=n)) * dr
        z = grid.geometry.z_min_m + (cj + gen.uniform(0.05, 0.95, size=n)) * dz
        v = gen.normal(loc=[2.0e4, -1.0e4, 5.0e5], scale=[3.0e5, 4.0e5, 2.0e5], size=(n, 3))
        w = gen.uniform(5.0, 20.0, size=n) * 1.0e5
        parts.append(WeightedParticleArrays(r, z, v[:, 0], v[:, 1], v[:, 2], w))

    plasma = parts[0]
    for p in parts[1:]:
        plasma = plasma.append(p)

    cfg = ResamplingConfig(target_ppc_min=16, target_ppc_max=64, min_weight=1.0e5)
    res = resample_particles_cpu(plasma, grid, cfg)

    assert res.merged_in > res.merged_out > 0
    assert res.split_in > 0 and res.split_out == 2 * res.split_in
    assert res.rel_weight_err < 1e-14
    assert res.rel_momentum_err < 1e-13
    assert res.rel_energy_err < 1e-13
    _assert_exact_conservation(plasma, res.particles, w_tol=1e-14, p_tol=1e-13, e_tol=1e-13, cm_tol=1e-14)

    # Check per-cell conservation and PPC bounds
    ci_in, cj_in, _, _ = cell_index(grid, plasma.r_m, plasma.z_m)
    ci_out, cj_out, _, _ = cell_index(grid, res.particles.r_m, res.particles.z_m)
    for (ci, cj), n_orig in cell_counts.items():
        m_in = (ci_in == ci) & (cj_in == cj)
        m_out = (ci_out == ci) & (cj_out == cj)
        n_new = int(np.count_nonzero(m_out))
        assert n_new <= cfg.target_ppc_max
        if n_orig < cfg.target_ppc_min:
            assert n_new > n_orig
        elif n_orig <= cfg.target_ppc_max:
            assert n_new == n_orig
        _assert_exact_conservation(
            plasma.select(m_in), res.particles.select(m_out),
            w_tol=1e-14, p_tol=1e-13, e_tol=1e-13, cm_tol=1e-14,
        )


def test_density_gradient_100x_core_vs_plume_preserves_temperature_and_invariants() -> None:
    """100x density contrast: 500 PPC dense core vs. 4 PPC sparse plume."""

    grid = _make_grid(nr=4, nz=8)
    dr, dz = grid.dr_m, grid.dz_m
    gen = np.random.default_rng(314159)

    te_ev = 8.0
    v_th = np.sqrt(te_ev * EV_J / ELECTRON_MASS_KG)

    core_cells = [(ci, cj) for ci in range(4) for cj in range(4)]
    plume_cells = [(ci, cj) for ci in range(4) for cj in range(4, 8)]

    chunks: list[WeightedParticleArrays] = []
    # Core: 500 PPC * w = 1.0e6 = 5.0e8 particles/cell
    for ci, cj in core_cells:
        n = 500
        r = (ci + gen.uniform(0.05, 0.95, size=n)) * dr
        z = grid.geometry.z_min_m + (cj + gen.uniform(0.05, 0.95, size=n)) * dz
        v = gen.normal(0.0, v_th, size=(n, 3))
        w = np.full(n, 1.0e6, dtype=np.float64)
        chunks.append(WeightedParticleArrays(r, z, v[:, 0], v[:, 1], v[:, 2], w))

    # Plume: 4 PPC * w = 1.25e6 = 5.0e6 particles/cell -> exact 100x density contrast
    for ci, cj in plume_cells:
        n = 4
        r = (ci + gen.uniform(0.05, 0.95, size=n)) * dr
        z = grid.geometry.z_min_m + (cj + gen.uniform(0.05, 0.95, size=n)) * dz
        v = gen.normal(0.0, v_th, size=(n, 3))
        w = np.full(n, 1.25e6, dtype=np.float64)
        chunks.append(WeightedParticleArrays(r, z, v[:, 0], v[:, 1], v[:, 2], w))

    plasma = chunks[0]
    for c in chunks[1:]:
        plasma = plasma.append(c)

    te_before, tdir_before = _electron_temperature_ev(plasma)
    cfg = ResamplingConfig(target_ppc_min=16, target_ppc_max=128, min_weight=1.0e4, max_weight_ratio=100.0)

    # First resampling pass
    res1 = resample_particles_cpu(plasma, grid, cfg)
    assert res1.rel_weight_err < 1e-12
    assert res1.rel_momentum_err < 1e-12
    assert res1.rel_energy_err < 1e-12
    _assert_exact_conservation(plasma, res1.particles, w_tol=1e-12, p_tol=1e-12, e_tol=1e-12, cm_tol=1e-12)

    ci1, cj1, _, _ = cell_index(grid, res1.particles.r_m, res1.particles.z_m)
    core_ppcs_1 = [int(np.count_nonzero((ci1 == ci) & (cj1 == cj))) for ci, cj in core_cells]
    plume_ppcs_1 = [int(np.count_nonzero((ci1 == ci) & (cj1 == cj))) for ci, cj in plume_cells]

    assert max(core_ppcs_1) <= cfg.target_ppc_max
    assert min(core_ppcs_1) >= cfg.target_ppc_min
    assert all(ppc == 8 for ppc in plume_ppcs_1)  # 4 -> 8 toward target_ppc_min=16

    te_after1, tdir_after1 = _electron_temperature_ev(res1.particles)
    assert abs(te_after1 - te_before) / te_before < 1e-12
    assert np.all(np.abs(tdir_after1 - tdir_before) / tdir_before < 0.03)

    # Second pass brings plume all the way to target_ppc_min=16 while leaving core untouched
    res2 = resample_particles_cpu(res1.particles, grid, cfg)
    ci2, cj2, _, _ = cell_index(grid, res2.particles.r_m, res2.particles.z_m)
    plume_ppcs_2 = [int(np.count_nonzero((ci2 == ci) & (cj2 == cj))) for ci, cj in plume_cells]
    assert all(ppc == cfg.target_ppc_min for ppc in plume_ppcs_2)
    assert res2.merged_in == 0
    _assert_exact_conservation(plasma, res2.particles, w_tol=1e-12, p_tol=1e-12, e_tol=1e-12, cm_tol=1e-12)
    te_after2, _ = _electron_temperature_ev(res2.particles)
    assert abs(te_after2 - te_before) / te_before < 1e-12


# --------------------------------------------------------------------------- multi-species charge_state separation


def test_multispecies_charge_state_never_merged_across_states() -> None:
    """Xe+ (q=1), Xe2+ (q=2), and Xe3+ (q=3) in the same cells are never merged together."""

    grid = _make_grid(nr=2, nz=2)
    dr, dz = grid.dr_m, grid.dz_m
    gen = np.random.default_rng(777)

    # Same cell (0, 0) contains 150 Xe+, 100 Xe2+, and 5 Xe3+!
    # Also cell (1, 1) contains 60 Xe+ and 60 Xe2+ (total 120 > ppc_max=40, each 60 > 40).
    specs = [
        (0, 0, 1, 150, 1.0e6, 1.5e4),
        (0, 0, 2, 100, 5.0e5, 2.2e4),
        (0, 0, 3, 5, 2.0e5, 3.0e4),
        (1, 1, 1, 60, 8.0e5, 1.8e4),
        (1, 1, 2, 60, 4.0e5, 2.5e4),
    ]
    parts: list[WeightedParticleArrays] = []
    for ci, cj, q_val, n, w0, vz0 in specs:
        r = (ci + gen.uniform(0.1, 0.9, size=n)) * dr
        z = grid.geometry.z_min_m + (cj + gen.uniform(0.1, 0.9, size=n)) * dz
        vr = gen.normal(0.0, 2.0e3, size=n)
        vt = gen.normal(0.0, 2.0e3, size=n)
        vz = gen.normal(vz0, 3.0e3, size=n)
        w = gen.uniform(0.8, 1.2, size=n) * w0
        q = np.full(n, q_val, dtype=np.int32)
        parts.append(WeightedParticleArrays(r, z, vr, vt, vz, w, q))

    plasma = parts[0]
    for p in parts[1:]:
        plasma = plasma.append(p)

    cfg = ResamplingConfig(target_ppc_min=10, target_ppc_max=40, min_weight=1.0e4)
    res = resample_particles_cpu(plasma, grid, cfg)
    assert res.particles.charge_state is not None
    assert set(np.unique(res.particles.charge_state).tolist()) == {1, 2, 3}

    # Global conservation
    _assert_exact_conservation(plasma, res.particles, w_tol=1e-14, p_tol=1e-13, e_tol=1e-13, cm_tol=1e-14)

    # Strict per-(cell, charge_state) conservation proves zero cross-charge mixing
    ci_in, cj_in, _, _ = cell_index(grid, plasma.r_m, plasma.z_m)
    ci_out, cj_out, _, _ = cell_index(grid, res.particles.r_m, res.particles.z_m)
    for ci, cj, q_val, n_orig, _, _ in specs:
        m_in = (ci_in == ci) & (cj_in == cj) & (plasma.charge_state == q_val)
        m_out = (ci_out == ci) & (cj_out == cj) & (res.particles.charge_state == q_val)
        n_new = int(np.count_nonzero(m_out))
        assert n_new <= cfg.target_ppc_max
        if n_orig < cfg.target_ppc_min:
            assert n_new == 2 * n_orig  # 5 -> 10
        _assert_exact_conservation(
            plasma.select(m_in), res.particles.select(m_out),
            w_tol=1e-14, p_tol=1e-13, e_tol=1e-13, cm_tol=1e-14,
        )


# --------------------------------------------------------------------------- edge cases & config options


def test_empty_and_config_variants() -> None:
    grid = _make_grid(nr=2, nz=2)
    empty = WeightedParticleArrays.empty()
    res_empty = resample_particles_cpu(empty, grid)
    assert res_empty.particles.count == 0
    assert res_empty.rel_weight_err == 0.0
    assert res_empty.rel_momentum_err == 0.0
    assert res_empty.rel_energy_err == 0.0

    # Tight max_weight_ratio caps output weight while preserving exact conservation
    gen = np.random.default_rng(99)
    n = 120
    p = WeightedParticleArrays(
        r_m=gen.uniform(0.1, 0.9, size=n) * grid.dr_m,
        z_m=gen.uniform(0.1, 0.9, size=n) * grid.dz_m,
        vr_m_per_s=gen.normal(0.0, 1.0e5, size=n),
        vt_m_per_s=gen.normal(0.0, 1.0e5, size=n),
        vz_m_per_s=gen.normal(0.0, 1.0e5, size=n),
        weight=np.full(n, 10.0),
    )
    cfg_tight = ResamplingConfig(target_ppc_min=4, target_ppc_max=16, min_weight=1.0, max_weight_ratio=2.0)
    res_tight = resample_particles_cpu(p, grid, cfg_tight)
    assert float(np.max(res_tight.particles.weight)) <= 20.0 + 1e-12
    _assert_exact_conservation(p, res_tight.particles, w_tol=1e-14, p_tol=1e-13, e_tol=1e-13, cm_tol=1e-14)

    # velocity_bins_per_axis = 3 with small target_ppc_max triggers coarse fallback cleanly
    cfg_coarse = ResamplingConfig(
        target_ppc_min=4, target_ppc_max=10, min_weight=1.0, velocity_bins_per_axis=3
    )
    res_coarse = resample_particles_cpu(p, grid, cfg_coarse)
    assert res_coarse.particles.count <= 10
    _assert_exact_conservation(p, res_coarse.particles, w_tol=1e-14, p_tol=1e-13, e_tol=1e-13, cm_tol=1e-14)

    # velocity_bins_per_axis = 1
    cfg_b1 = ResamplingConfig(target_ppc_min=4, target_ppc_max=20, min_weight=1.0, velocity_bins_per_axis=1)
    res_b1 = resample_particles_cpu(p, grid, cfg_b1)
    assert res_b1.particles.count <= 20
    _assert_exact_conservation(p, res_b1.particles, w_tol=1e-14, p_tol=1e-13, e_tol=1e-13, cm_tol=1e-14)


# --------------------------------------------------------------------------- Warp CPU & CUDA parity


def _build_parity_fixture(grid: Grid2D) -> WeightedParticleArrays:
    dr, dz = grid.dr_m, grid.dz_m
    gen = np.random.default_rng(20261130)
    specs = [
        # (ci, cj, q, count, w_lo, w_hi)
        (0, 0, 1, 200, 1.0e5, 3.0e5),  # overcrowded
        (0, 0, 2, 5, 2.0e5, 5.0e5),    # sparse, same cell different charge
        (1, 1, 1, 24, 1.0e5, 2.0e5),   # in-range
        (2, 3, 1, 4, 1.5e5, 4.0e5),    # sparse
        (3, 5, 3, 160, 0.5e5, 2.5e5),  # overcrowded Xe3+
    ]
    parts: list[WeightedParticleArrays] = []
    for ci, cj, q_val, n, w_lo, w_hi in specs:
        r = (ci + gen.uniform(0.05, 0.95, size=n)) * dr
        z = grid.geometry.z_min_m + (cj + gen.uniform(0.05, 0.95, size=n)) * dz
        v = gen.normal(loc=[1.0e4 * q_val, -2.0e4, 3.0e5], scale=[2.0e5, 1.5e5, 2.5e5], size=(n, 3))
        w = gen.uniform(w_lo, w_hi, size=n)
        q = np.full(n, q_val, dtype=np.int32)
        parts.append(WeightedParticleArrays(r, z, v[:, 0], v[:, 1], v[:, 2], w, q))
    out = parts[0]
    for p in parts[1:]:
        out = out.append(p)
    return out


def _assert_warp_matches_cpu(
    plasma: WeightedParticleArrays,
    grid: Grid2D,
    cfg: ResamplingConfig,
    device: str,
) -> None:
    cpu_res = resample_particles_cpu(plasma, grid, cfg)
    warp_res = resample_particles_warp(plasma, grid, cfg, device=device)

    assert warp_res.particles.count == cpu_res.particles.count
    assert warp_res.merged_in == cpu_res.merged_in
    assert warp_res.merged_out == cpu_res.merged_out
    assert warp_res.split_in == cpu_res.split_in
    assert warp_res.split_out == cpu_res.split_out
    assert warp_res.rel_weight_err < 1e-13
    assert warp_res.rel_momentum_err < 1e-13
    assert warp_res.rel_energy_err < 1e-13

    assert warp_res.particles.charge_state is not None
    assert cpu_res.particles.charge_state is not None
    assert np.array_equal(warp_res.particles.charge_state, cpu_res.particles.charge_state)
    np.testing.assert_allclose(warp_res.particles.r_m, cpu_res.particles.r_m, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(warp_res.particles.z_m, cpu_res.particles.z_m, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(warp_res.particles.vr_m_per_s, cpu_res.particles.vr_m_per_s, rtol=1e-11, atol=1e-6)
    np.testing.assert_allclose(warp_res.particles.vt_m_per_s, cpu_res.particles.vt_m_per_s, rtol=1e-11, atol=1e-6)
    np.testing.assert_allclose(warp_res.particles.vz_m_per_s, cpu_res.particles.vz_m_per_s, rtol=1e-11, atol=1e-6)
    np.testing.assert_allclose(warp_res.particles.weight, cpu_res.particles.weight, rtol=1e-13, atol=0.0)


@pytest.mark.skipif(wp is None or not device_available("cpu"), reason="Warp CPU device required")
@pytest.mark.parametrize(
    "cfg",
    [
        ResamplingConfig(target_ppc_min=12, target_ppc_max=48, min_weight=5.0e4, velocity_bins_per_axis=2),
        ResamplingConfig(target_ppc_min=12, target_ppc_max=48, min_weight=5.0e4, velocity_bins_per_axis=1),
        ResamplingConfig(target_ppc_min=12, target_ppc_max=48, min_weight=5.0e4, velocity_bins_per_axis=3),
        ResamplingConfig(target_ppc_min=4, target_ppc_max=10, min_weight=5.0e4, velocity_bins_per_axis=3),
        ResamplingConfig(target_ppc_min=12, target_ppc_max=48, min_weight=5.0e4, max_weight_ratio=3.0),
    ],
)
def test_warp_cpu_parity_with_numpy_reference(cfg: ResamplingConfig) -> None:
    """Warp cell-parallel resampler on CPU matches the NumPy reference across all modes."""

    grid = _make_grid(nr=4, nz=6)
    plasma = _build_parity_fixture(grid)
    _assert_warp_matches_cpu(plasma, grid, cfg, device="cpu")

    # Empty input on Warp CPU
    empty_res = resample_particles_warp(WeightedParticleArrays.empty(), grid, cfg, device="cpu")
    assert empty_res.particles.count == 0


@pytest.mark.skipif(wp is None or not device_available("cuda:0"), reason="CUDA device required")
def test_warp_cuda_parity_with_cpu_reference() -> None:
    """CUDA Warp cell-parallel resampler matches the CPU reference to machine precision."""

    grid = _make_grid(nr=4, nz=6)
    plasma = _build_parity_fixture(grid)
    for cfg in (
        ResamplingConfig(target_ppc_min=12, target_ppc_max=48, min_weight=5.0e4, velocity_bins_per_axis=2),
        ResamplingConfig(target_ppc_min=4, target_ppc_max=10, min_weight=5.0e4, velocity_bins_per_axis=3),
        ResamplingConfig(target_ppc_min=12, target_ppc_max=48, min_weight=5.0e4, max_weight_ratio=3.0),
    ):
        _assert_warp_matches_cpu(plasma, grid, cfg, device="cuda:0")
