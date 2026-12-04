"""Constrained Pareto dominance, NSGA-II non-dominated sorting, crowding distance, and hypervolume."""

from __future__ import annotations

import numpy as np


def _dominates_constrained(
    obj_a: np.ndarray,
    cv_a: float,
    obj_b: np.ndarray,
    cv_b: float,
) -> bool:
    """Deb's feasibility-first constrained dominance (minimization convention)."""
    if cv_a <= 0.0 and cv_b > 0.0:
        return True
    if cv_a > 0.0 and cv_b <= 0.0:
        return False
    if cv_a > 0.0 and cv_b > 0.0:
        return cv_a < cv_b
    return bool(np.all(obj_a <= obj_b) and np.any(obj_a < obj_b))


def fast_non_dominated_sort(
    objectives_min: np.ndarray,
    constraint_violations: np.ndarray | None = None,
) -> list[list[int]]:
    """Return Pareto fronts ``[F_0, F_1, ...]`` (indices into rows of ``objectives_min``)."""
    n = int(objectives_min.shape[0])
    if n == 0:
        return []
    cvs = (
        np.zeros(n, dtype=np.float64)
        if constraint_violations is None
        else np.asarray(constraint_violations, dtype=np.float64)
    )

    dominated_sets: list[list[int]] = [[] for _ in range(n)]
    domination_counts = np.zeros(n, dtype=np.int64)
    fronts: list[list[int]] = [[]]

    for p in range(n):
        for q in range(p + 1, n):
            if _dominates_constrained(objectives_min[p], cvs[p], objectives_min[q], cvs[q]):
                dominated_sets[p].append(q)
                domination_counts[q] += 1
            elif _dominates_constrained(objectives_min[q], cvs[q], objectives_min[p], cvs[p]):
                dominated_sets[q].append(p)
                domination_counts[p] += 1

    for p in range(n):
        if domination_counts[p] == 0:
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        next_front: list[int] = []
        for p in fronts[i]:
            for q in dominated_sets[p]:
                domination_counts[q] -= 1
                if domination_counts[q] == 0:
                    next_front.append(q)
        i += 1
        if next_front:
            fronts.append(next_front)
    return fronts


def pareto_front_indices(
    objectives_min: np.ndarray,
    constraint_violations: np.ndarray | None = None,
) -> list[int]:
    """Return indices of the rank-0 constrained non-dominated Pareto front."""
    fronts = fast_non_dominated_sort(objectives_min, constraint_violations)
    return fronts[0] if fronts else []


def crowding_distance(objectives_min: np.ndarray, front: list[int]) -> np.ndarray:
    """Compute NSGA-II crowding distance for one Pareto front."""
    k = len(front)
    if k == 0:
        return np.zeros(0, dtype=np.float64)
    if k <= 2:
        return np.full(k, np.inf, dtype=np.float64)

    sub = objectives_min[front]
    m = sub.shape[1]
    dist = np.zeros(k, dtype=np.float64)
    for obj_idx in range(m):
        order = np.argsort(sub[:, obj_idx])
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        span = float(sub[order[-1], obj_idx] - sub[order[0], obj_idx])
        if span <= 1.0e-12:
            continue
        for pos in range(1, k - 1):
            dist[order[pos]] += (sub[order[pos + 1], obj_idx] - sub[order[pos - 1], obj_idx]) / span
    return dist


def hypervolume_mc(
    objectives_min: np.ndarray,
    ref_point_min: np.ndarray,
    *,
    constraint_violations: np.ndarray | None = None,
    n_samples: int = 20000,
    seed: int = 42,
) -> float:
    """Estimate dominated hypervolume (minimization convention) via Monte Carlo sampling.

    Filters to feasible points strictly dominating ``ref_point_min`` in every objective.
    """
    pts = np.asarray(objectives_min, dtype=np.float64)
    ref = np.asarray(ref_point_min, dtype=np.float64)
    if pts.size == 0:
        return 0.0
    if constraint_violations is not None:
        feas = np.asarray(constraint_violations, dtype=np.float64) <= 0.0
        pts = pts[feas]
    if pts.shape[0] == 0:
        return 0.0

    valid = np.all(pts < ref[None, :], axis=1)
    pts = pts[valid]
    if pts.shape[0] == 0:
        return 0.0

    ideal = np.min(pts, axis=0)
    box_vol = float(np.prod(np.maximum(ref - ideal, 0.0)))
    if box_vol <= 0.0:
        return 0.0

    # Keep only non-dominated points for fast membership check
    nd = pareto_front_indices(pts)
    nd_pts = pts[nd]

    rng = np.random.default_rng(seed)
    samples = rng.uniform(ideal, ref, size=(n_samples, ref.shape[0]))
    # Sample s is dominated if exists p in nd_pts with all(p <= s)
    chunk = 2048
    dominated = 0
    for start in range(0, n_samples, chunk):
        s_blk = samples[start : start + chunk]  # (C, M)
        dom = np.any(np.all(nd_pts[None, :, :] <= s_blk[:, None, :], axis=-1), axis=1)
        dominated += int(np.sum(dom))
    return float(box_vol * (dominated / float(n_samples)))
