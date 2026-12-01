"""Tests and benchmark for W9: Fast Exact 3D W_2 Wasserstein Resampling Diagnostic.

Verifies that :func:`exact_2atom_w2_squared`, :func:`exact_2atom_w2_distance`, and
:func:`merge_cluster_n_to_2_w2_metric` in :mod:`cft_revival.pic2d.particle_resampling`
match full Kantorovich optimal-transport LP solutions (``scipy.optimize.linprog`` with
HiGHS) to ``< 1e-13`` across dimensions, weight skews, target splits, degenerate/collinear
edge cases, and real :func:`merge_cluster_n_to_2` outputs, while achieving ``>= 10x``
(typically ``25x-36x+``) speedup over HiGHS LP.
"""

from __future__ import annotations

from math import isclose, sqrt
from time import perf_counter

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

from cft_revival.pic2d.models import PIC2DValidationError
from cft_revival.pic2d.particle_resampling import (
    WeightedParticleArrays,
    exact_2atom_w2_distance,
    exact_2atom_w2_squared,
    merge_cluster_n_to_2,
    merge_cluster_n_to_2_w2_metric,
)


def _lp_2atom_w2_squared(
    points: np.ndarray,
    weights: np.ndarray,
    target_points: np.ndarray,
    target_weights: np.ndarray | None = None,
) -> float:
    """Reference exact W_2^2 via full Kantorovich optimal-transport LP (SciPy HiGHS)."""

    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[:, None]
    tpts = np.asarray(target_points, dtype=np.float64)
    if tpts.ndim == 1:
        tpts = tpts[:, None]

    p = np.asarray(weights, dtype=np.float64)
    p = p / np.sum(p)
    if target_weights is None:
        q = np.array([0.5, 0.5], dtype=np.float64)
    else:
        q = np.asarray(target_weights, dtype=np.float64)
        q = q / np.sum(q)

    n = pts.shape[0]
    diff0 = pts - tpts[0]
    diff1 = pts - tpts[1]
    c = np.concatenate((np.sum(diff0 * diff0, axis=1), np.sum(diff1 * diff1, axis=1)))

    # Variables: [pi_{0..n-1, 0}, pi_{0..n-1, 1}] >= 0
    # Constraints:
    #   rows 0..n-1: pi_{i, 0} + pi_{i, 1} = p_i
    #   row n:       sum_i pi_{i, 0} = q_0
    #   row n + 1:   sum_i pi_{i, 1} = q_1
    idx = np.arange(n, dtype=np.int64)
    rows = np.concatenate((idx, idx, np.full(n, n, dtype=np.int64), np.full(n, n + 1, dtype=np.int64)))
    cols = np.concatenate((idx, idx + n, idx, idx + n))
    data = np.ones(4 * n, dtype=np.float64)
    a_eq = csc_matrix((data, (rows, cols)), shape=(n + 2, 2 * n))
    b_eq = np.concatenate((p, q))

    res = linprog(c, A_eq=a_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
    assert res.success, f"HiGHS LP failed: {res.message}"
    return max(float(res.fun), 0.0)


def _lp_2atom_w2_distance(
    points: np.ndarray,
    weights: np.ndarray,
    target_points: np.ndarray,
    target_weights: np.ndarray | None = None,
) -> float:
    return sqrt(_lp_2atom_w2_squared(points, weights, target_points, target_weights))


def _relative_err(got: float, ref: float) -> float:
    return abs(got - ref) / max(abs(ref), 1.0)


@pytest.mark.parametrize("n_points", [3, 8, 32, 64, 128])
@pytest.mark.parametrize("weight_mode", ["uniform", "skewed"])
@pytest.mark.parametrize("alpha", [0.5, 0.25, 0.8])
def test_exact_w2_matches_lp_random_3d_clouds(
    n_points: int,
    weight_mode: str,
    alpha: float,
) -> None:
    """Exact 1D Kantorovich reduction matches full HiGHS LP to < 1e-13 across 3D clouds."""

    seed = 1000 * n_points + (17 if weight_mode == "uniform" else 53) + round(100 * alpha)
    rng = np.random.default_rng(seed)

    points = rng.normal(loc=np.array([1.2, -0.7, 3.5]), scale=np.array([2.0, 0.5, 1.3]), size=(n_points, 3))
    target_points = rng.normal(loc=np.array([1.0, -0.5, 3.2]), scale=1.5, size=(2, 3))

    if weight_mode == "uniform":
        weights = np.ones(n_points, dtype=np.float64)
    else:
        # Highly skewed weights spanning 6 orders of magnitude
        weights = np.power(10.0, rng.uniform(-3.0, 3.0, size=n_points))

    target_weights = np.array([alpha, 1.0 - alpha], dtype=np.float64)
    # Also exercise unnormalized target weights by scaling by an arbitrary positive factor
    scaled_target_weights = 7.3 * target_weights

    w2_exact = exact_2atom_w2_distance(points, weights, target_points, scaled_target_weights)
    w2_sq_exact = exact_2atom_w2_squared(points, weights, target_points, scaled_target_weights)
    w2_lp = _lp_2atom_w2_distance(points, weights, target_points, target_weights)

    assert _relative_err(w2_exact, w2_lp) < 1.0e-13
    assert isclose(w2_sq_exact, w2_exact * w2_exact, rel_tol=1.0e-14, abs_tol=1.0e-15)

    if alpha == 0.5:
        w2_default = exact_2atom_w2_distance(points, weights, target_points, target_weights=None)
        assert _relative_err(w2_default, w2_exact) < 1.0e-14


def test_exact_w2_collinear_and_orthogonal_ties() -> None:
    """Collinear points along u and coplanar ties orthogonal to u match LP to < 1e-13."""

    rng = np.random.default_rng(202604)

    # 1. All points strictly collinear along an oblique 3D line
    direction = np.array([0.3, -0.6, 0.7416198487095663], dtype=np.float64)
    t = rng.uniform(-10.0, 10.0, size=45)
    pts_collinear = np.outer(t, direction) + np.array([4.0, -2.0, 9.0])
    target_collinear = np.vstack(
        (
            np.array([4.0, -2.0, 9.0]) - 3.5 * direction,
            np.array([4.0, -2.0, 9.0]) + 4.2 * direction,
        )
    )
    w_collinear = np.power(10.0, rng.uniform(-2.0, 2.0, size=45))
    for alpha in (0.5, 0.25, 0.8):
        tw = np.array([alpha, 1.0 - alpha])
        got = exact_2atom_w2_distance(pts_collinear, w_collinear, target_collinear, tw)
        ref = _lp_2atom_w2_distance(pts_collinear, w_collinear, target_collinear, tw)
        assert _relative_err(got, ref) < 1.0e-13

    # 2. Many points lying on hyperplanes orthogonal to u (massive exact ties in s_i)
    y0 = np.array([0.0, 0.0, -2.0])
    y1 = np.array([0.0, 0.0, 2.0])
    z_levels = np.repeat(np.array([-1.0, 0.0, 1.0]), 12)
    xy = rng.normal(0.0, 5.0, size=(36, 2))
    pts_tied = np.column_stack((xy, z_levels))
    w_tied = rng.uniform(0.1, 10.0, size=36)
    for alpha in (0.5, 0.25, 0.8):
        tw = np.array([alpha, 1.0 - alpha])
        got = exact_2atom_w2_distance(pts_tied, w_tied, np.vstack((y0, y1)), tw)
        ref = _lp_2atom_w2_distance(pts_tied, w_tied, np.vstack((y0, y1)), tw)
        assert _relative_err(got, ref) < 1.0e-13


def test_exact_w2_degenerate_target_and_boundary_cases() -> None:
    """Degenerate y_0 == y_1, zero distance, N=1, boundary alphas, high drift, and d != 3."""

    rng = np.random.default_rng(777)
    pts = rng.normal(size=(37, 3))
    w = np.power(10.0, rng.uniform(-2.0, 2.0, size=37))
    p = w / np.sum(w)

    # Degenerate y_0 == y_1
    y_same = np.array([1.5, -2.5, 0.75], dtype=np.float64)
    tpts_deg = np.vstack((y_same, y_same))
    expected_deg = sqrt(float(np.sum(p * np.sum((pts - y_same) ** 2, axis=1))))
    for alpha in (0.5, 0.25, 0.8):
        tw = np.array([alpha, 1.0 - alpha])
        got = exact_2atom_w2_distance(pts, w, tpts_deg, tw)
        ref = _lp_2atom_w2_distance(pts, w, tpts_deg, tw)
        assert _relative_err(got, expected_deg) < 1.0e-14
        assert _relative_err(got, ref) < 1.0e-13

    # Exact zero distance when source matches the 2-atom target measure
    y0 = np.array([10.0, -5.0, 3.0])
    y1 = np.array([-4.0, 8.0, 12.0])
    pts_exact = np.vstack((y0, y0, y1, y1, y1))
    w_exact = np.array([0.1, 0.15, 0.25, 0.25, 0.25])
    assert exact_2atom_w2_squared(pts_exact, w_exact, np.vstack((y0, y1)), np.array([0.25, 0.75])) == 0.0
    assert exact_2atom_w2_distance(pts_exact, w_exact, np.vstack((y0, y1)), np.array([0.25, 0.75])) == 0.0

    # Boundary splits alpha = 0 and alpha = 1
    d0 = sqrt(float(np.sum(p * np.sum((pts - y0) ** 2, axis=1))))
    d1 = sqrt(float(np.sum(p * np.sum((pts - y1) ** 2, axis=1))))
    assert _relative_err(exact_2atom_w2_distance(pts, w, np.vstack((y0, y1)), np.array([1.0, 0.0])), d0) < 1.0e-14
    assert _relative_err(exact_2atom_w2_distance(pts, w, np.vstack((y0, y1)), np.array([0.0, 1.0])), d1) < 1.0e-14

    # Single-atom source (N = 1)
    x_single = np.array([[2.0, -1.0, 4.0]])
    tw_single = np.array([0.3, 0.7])
    expected_single = sqrt(
        0.3 * float(np.sum((x_single[0] - y0) ** 2)) + 0.7 * float(np.sum((x_single[0] - y1) ** 2))
    )
    got_single = exact_2atom_w2_distance(x_single, np.array([5.0]), np.vstack((y0, y1)), tw_single)
    ref_single = _lp_2atom_w2_distance(x_single, np.array([5.0]), np.vstack((y0, y1)), tw_single)
    assert _relative_err(got_single, expected_single) < 1.0e-14
    assert _relative_err(got_single, ref_single) < 1.0e-13

    # Swap symmetry: (y0, y1, [a, 1-a]) == (y1, y0, [1-a, a])
    tw = np.array([0.27, 0.73])
    w2_fwd = exact_2atom_w2_distance(pts, w, np.vstack((y0, y1)), tw)
    w2_rev = exact_2atom_w2_distance(pts, w, np.vstack((y1, y0)), tw[::-1])
    assert _relative_err(w2_fwd, w2_rev) < 1.0e-14

    # Large constant drift offset (cancellation resilience)
    drift = np.array([1.0e6, -2.5e6, 4.0e6])
    pts_shifted = pts * 1.0e2 + drift
    tpts_shifted = np.vstack((y0, y1)) * 1.0e2 + drift
    got_shifted = exact_2atom_w2_distance(pts_shifted, w, tpts_shifted, tw)
    ref_shifted = _lp_2atom_w2_distance(pts_shifted, w, tpts_shifted, tw)
    assert _relative_err(got_shifted, ref_shifted) < 1.0e-13
    assert _relative_err(got_shifted, 1.0e2 * w2_fwd) < 1.0e-12

    # Arbitrary dimensions d = 1 (1-D and 2-D shapes), d = 2, d = 5
    pts_1d = rng.normal(size=29)
    tpts_1d = np.array([-0.8, 1.1])
    w_1d = rng.uniform(0.5, 5.0, size=29)
    got_1d = exact_2atom_w2_distance(pts_1d, w_1d, tpts_1d, tw)
    got_1d_col = exact_2atom_w2_distance(pts_1d[:, None], w_1d, tpts_1d[:, None], tw)
    ref_1d = _lp_2atom_w2_distance(pts_1d[:, None], w_1d, tpts_1d[:, None], tw)
    assert _relative_err(got_1d, ref_1d) < 1.0e-13
    assert _relative_err(got_1d_col, ref_1d) < 1.0e-13

    for dim in (2, 5):
        pts_d = rng.normal(size=(25, dim))
        tpts_d = rng.normal(size=(2, dim))
        w_d = np.power(10.0, rng.uniform(-2.0, 2.0, size=25))
        got_d = exact_2atom_w2_distance(pts_d, w_d, tpts_d, tw)
        ref_d = _lp_2atom_w2_distance(pts_d, w_d, tpts_d, tw)
        assert _relative_err(got_d, ref_d) < 1.0e-13


@pytest.mark.parametrize(
    ("label", "n_particles", "skewed", "anisotropic", "cold"),
    [
        ("small_odd_uniform", 3, False, False, False),
        ("small_even_uniform", 4, False, False, False),
        ("medium_odd_skewed", 17, True, True, False),
        ("large_even_beam_skewed", 64, True, True, False),
        ("cold_zero_spread", 8, False, False, True),
    ],
)
def test_merge_cluster_n_to_2_conservation_and_exact_w2_metric(
    label: str,
    n_particles: int,
    skewed: bool,
    anisotropic: bool,
    cold: bool,
) -> None:
    """Real merge_cluster_n_to_2 outputs conserve mass/momentum/energy and match LP W_2."""

    rng = np.random.default_rng(abs(hash(label)) % (2**32))
    r_m = rng.uniform(0.002, 0.003, size=n_particles)
    z_m = rng.uniform(0.010, 0.011, size=n_particles)

    if cold:
        vr = np.full(n_particles, 1.5e4, dtype=np.float64)
        vt = np.full(n_particles, -3.2e3, dtype=np.float64)
        vz = np.full(n_particles, 2.8e4, dtype=np.float64)
    else:
        scales = np.array([2.5e3, 8.0e2, 9.0e3]) if anisotropic else np.array([4.0e3, 4.0e3, 4.0e3])
        vr = rng.normal(1.2e4, scales[0], size=n_particles)
        vt = rng.normal(-4.5e3, scales[1], size=n_particles)
        vz = rng.normal(3.0e4, scales[2], size=n_particles)

    w = np.power(10.0, rng.uniform(-2.0, 2.0, size=n_particles)) if skewed else np.full(n_particles, 12.5)
    cluster = WeightedParticleArrays(
        r_m=r_m,
        z_m=z_m,
        vr_m_per_s=vr,
        vt_m_per_s=vt,
        vz_m_per_s=vz,
        weight=w,
        charge_state=np.ones(n_particles, dtype=np.int32),
    )

    merged = merge_cluster_n_to_2(cluster)
    assert merged.count == 2

    # 1. Exact mass, 3D momentum, and kinetic energy conservation
    w_in = float(np.sum(cluster.weight))
    w_out = float(np.sum(merged.weight))
    assert abs(w_out - w_in) / w_in < 1.0e-14

    p_in = np.array(
        [
            float(np.sum(cluster.weight * cluster.vr_m_per_s)),
            float(np.sum(cluster.weight * cluster.vt_m_per_s)),
            float(np.sum(cluster.weight * cluster.vz_m_per_s)),
        ]
    )
    p_out = np.array(
        [
            float(np.sum(merged.weight * merged.vr_m_per_s)),
            float(np.sum(merged.weight * merged.vt_m_per_s)),
            float(np.sum(merged.weight * merged.vz_m_per_s)),
        ]
    )
    p_scale = float(np.sum(cluster.weight * np.sqrt(cluster.speed_squared())))
    assert float(np.linalg.norm(p_out - p_in)) / p_scale < 1.0e-14

    e_in = float(np.sum(cluster.weight * cluster.speed_squared()))
    e_out = float(np.sum(merged.weight * merged.speed_squared()))
    assert abs(e_out - e_in) / e_in < 1.0e-14

    # 2. Exact W_2 diagnostic matches HiGHS LP to < 1e-13
    diag = merge_cluster_n_to_2_w2_metric(
        cluster.vr_m_per_s,
        cluster.vt_m_per_s,
        cluster.vz_m_per_s,
        cluster.weight,
        merged.vr_m_per_s,
        merged.vt_m_per_s,
        merged.vz_m_per_s,
        merged.weight,
    )
    assert set(diag.keys()) == {"w2_m_per_s", "w2_normalized", "transport_fraction_split"}

    pts = np.column_stack((cluster.vr_m_per_s, cluster.vt_m_per_s, cluster.vz_m_per_s))
    tpts = np.column_stack((merged.vr_m_per_s, merged.vt_m_per_s, merged.vz_m_per_s))
    w2_lp = _lp_2atom_w2_distance(pts, cluster.weight, tpts, merged.weight)
    assert _relative_err(diag["w2_m_per_s"], w2_lp) < 1.0e-13

    # 3. Check normalized distortion and Kantorovich split fraction
    assert 0.0 <= diag["transport_fraction_split"] <= 1.0
    if cold:
        assert diag["w2_m_per_s"] == 0.0
        assert diag["w2_normalized"] == 0.0
        assert diag["transport_fraction_split"] == 0.0
    else:
        p_norm = cluster.weight / np.sum(cluster.weight)
        v_cm = np.sum(p_norm[:, None] * pts, axis=0)
        v_th = sqrt(float(np.sum(p_norm * np.sum((pts - v_cm) ** 2, axis=1))))
        assert isclose(diag["w2_normalized"], diag["w2_m_per_s"] / v_th, rel_tol=1.0e-14, abs_tol=1.0e-15)
        # For any energy- and momentum-conserving N-to-2 merge, W_2 <= sqrt(2) * v_th
        assert 0.0 <= diag["w2_normalized"] <= sqrt(2.0) + 1.0e-12

        if not skewed:
            if n_particles % 2 == 0:
                assert diag["transport_fraction_split"] == 0.0
            else:
                assert isclose(diag["transport_fraction_split"], 1.0 / n_particles, rel_tol=1.0e-14)

        # Galilean and scale invariance checks
        diag_shifted = merge_cluster_n_to_2_w2_metric(
            cluster.vr_m_per_s + 5.0e5,
            cluster.vt_m_per_s - 3.0e5,
            cluster.vz_m_per_s + 8.0e5,
            cluster.weight,
            merged.vr_m_per_s + 5.0e5,
            merged.vt_m_per_s - 3.0e5,
            merged.vz_m_per_s + 8.0e5,
            merged.weight,
        )
        assert _relative_err(diag_shifted["w2_m_per_s"], diag["w2_m_per_s"]) < 1.0e-11
        assert _relative_err(diag_shifted["w2_normalized"], diag["w2_normalized"]) < 1.0e-11

        diag_scaled = merge_cluster_n_to_2_w2_metric(
            3.5 * cluster.vr_m_per_s,
            3.5 * cluster.vt_m_per_s,
            3.5 * cluster.vz_m_per_s,
            cluster.weight,
            3.5 * merged.vr_m_per_s,
            3.5 * merged.vt_m_per_s,
            3.5 * merged.vz_m_per_s,
            merged.weight,
        )
        assert _relative_err(diag_scaled["w2_m_per_s"], 3.5 * diag["w2_m_per_s"]) < 1.0e-13
        assert _relative_err(diag_scaled["w2_normalized"], diag["w2_normalized"]) < 1.0e-13


def test_exact_w2_validation_errors() -> None:
    """Invalid shapes, non-finite inputs, negative weights, or zero mass fail closed."""

    pts = np.zeros((4, 3), dtype=np.float64)
    w = np.ones(4, dtype=np.float64)
    tpts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)

    with pytest.raises(PIC2DValidationError):
        exact_2atom_w2_squared(np.zeros((0, 3)), np.zeros(0), tpts)
    with pytest.raises(PIC2DValidationError):
        exact_2atom_w2_squared(pts, w, np.zeros((3, 3)))
    with pytest.raises(PIC2DValidationError):
        exact_2atom_w2_squared(pts, w, np.zeros((2, 2)))
    with pytest.raises(PIC2DValidationError):
        exact_2atom_w2_squared(pts, np.ones(3), tpts)
    with pytest.raises(PIC2DValidationError):
        exact_2atom_w2_squared(pts, np.array([1.0, -0.1, 1.0, 1.0]), tpts)
    with pytest.raises(PIC2DValidationError):
        exact_2atom_w2_squared(pts, np.zeros(4), tpts)
    with pytest.raises(PIC2DValidationError):
        exact_2atom_w2_squared(pts, w, tpts, target_weights=np.array([0.5, 0.3, 0.2]))
    with pytest.raises(PIC2DValidationError):
        exact_2atom_w2_squared(pts, w, tpts, target_weights=np.array([-0.5, 1.5]))
    with pytest.raises(PIC2DValidationError):
        exact_2atom_w2_squared(pts, w, tpts, target_weights=np.array([0.0, 0.0]))

    bad_pts = pts.copy()
    bad_pts[0, 0] = np.nan
    with pytest.raises(PIC2DValidationError):
        exact_2atom_w2_distance(bad_pts, w, tpts)

    with pytest.raises(PIC2DValidationError):
        merge_cluster_n_to_2_w2_metric(
            np.zeros(4), np.zeros(3), np.zeros(4), np.ones(4),
            np.zeros(2), np.zeros(2), np.zeros(2), np.ones(2),
        )
    with pytest.raises(PIC2DValidationError):
        merge_cluster_n_to_2_w2_metric(
            np.zeros(4), np.zeros(4), np.zeros(4), np.ones(4),
            np.zeros(3), np.zeros(3), np.zeros(3), np.ones(3),
        )


def test_exact_w2_speedup_benchmark_vs_highs_lp() -> None:
    """Benchmark exact 1D Kantorovich reduction vs SciPy HiGHS LP at N = 32, 64, 128."""

    rng = np.random.default_rng(20261201)
    n_trials_lp = 40
    n_trials_exact = 400

    print("\nW9 Exact 3D W_2 vs SciPy HiGHS LP Benchmark:")
    print(f"{'N':>5} | {'Exact (us)':>11} | {'HiGHS LP (us)':>13} | {'Speedup':>9} | {'Max Rel Err':>12}")
    print("-" * 62)

    for n_points in (32, 64, 128):
        clouds = [rng.normal(0.0, 5.0e3, size=(n_points, 3)) for _ in range(n_trials_lp)]
        weights_list = [np.power(10.0, rng.uniform(-2.0, 2.0, size=n_points)) for _ in range(n_trials_lp)]
        targets = [rng.normal(0.0, 5.0e3, size=(2, 3)) for _ in range(n_trials_lp)]
        tw = np.array([0.5, 0.5], dtype=np.float64)

        # Warm-up both paths and verify exact accuracy on every trial
        max_rel_err = 0.0
        for pts, w, tpts in zip(clouds, weights_list, targets, strict=True):
            d_exact = exact_2atom_w2_distance(pts, w, tpts, tw)
            d_lp = _lp_2atom_w2_distance(pts, w, tpts, tw)
            max_rel_err = max(max_rel_err, _relative_err(d_exact, d_lp))
        assert max_rel_err < 1.0e-13

        t0 = perf_counter()
        for i in range(n_trials_exact):
            j = i % n_trials_lp
            exact_2atom_w2_distance(clouds[j], weights_list[j], targets[j], tw)
        exact_us = (perf_counter() - t0) * 1.0e6 / n_trials_exact

        t0 = perf_counter()
        for pts, w, tpts in zip(clouds, weights_list, targets, strict=True):
            _lp_2atom_w2_distance(pts, w, tpts, tw)
        lp_us = (perf_counter() - t0) * 1.0e6 / n_trials_lp

        speedup = lp_us / exact_us
        print(f"{n_points:5d} | {exact_us:11.2f} | {lp_us:13.2f} | {speedup:8.1f}x | {max_rel_err:12.3e}")
        assert speedup >= 10.0, f"Expected >= 10x speedup at N={n_points}, got {speedup:.2f}x"
