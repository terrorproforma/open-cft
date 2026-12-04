"""Multi-objective NSGA-II optimizer & Surrogate-Assisted Active-Learning wave proposer.

Combines:
  1. ``NSGA2Optimizer`` — pure-NumPy SBX + polynomial-mutation NSGA-II with Deb
     feasibility-first tournament selection, running 10,000+ evaluations over our
     0.55 ms neural surrogates in seconds.
  2. ``propose_active_learning_wave`` — builds the next parallel GCP Spot GPU batch
     by blending:
       * Pareto exploitation candidates (diverse non-dominated points from NSGA-II on
         the neural surrogate), AND
       * Epistemic/aleatoric exploration candidates (highest surrogate predictive
         uncertainty across a dense space-filling pool, preventing blind spots).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .pareto import crowding_distance, fast_non_dominated_sort
from .space import DesignSpace


@dataclass
class NSGA2Config:
    pop_size: int = 64
    generations: int = 40
    crossover_prob: float = 0.9
    eta_c: float = 15.0
    mutation_prob: float | None = None  # defaults to 1 / dim
    eta_m: float = 20.0
    seed: int = 42


def _sbx_crossover(
    p1: np.ndarray,
    p2: np.ndarray,
    eta_c: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    u = rng.uniform(0.0, 1.0, size=p1.shape)
    beta = np.where(
        u <= 0.5,
        (2.0 * u) ** (1.0 / (eta_c + 1.0)),
        (1.0 / np.maximum(2.0 * (1.0 - u), 1.0e-12)) ** (1.0 / (eta_c + 1.0)),
    )
    c1 = np.clip(0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2), 0.0, 1.0)
    c2 = np.clip(0.5 * ((1.0 - beta) * p1 + (1.0 + beta) * p2), 0.0, 1.0)
    return c1, c2


def _poly_mutation(
    x: np.ndarray,
    prob: float,
    eta_m: float,
    rng: np.random.Generator,
) -> np.ndarray:
    out = x.copy()
    mask = rng.uniform(0.0, 1.0, size=x.shape) < prob
    if not np.any(mask):
        return out
    u = rng.uniform(0.0, 1.0, size=x.shape)
    delta = np.where(
        u < 0.5,
        (2.0 * u) ** (1.0 / (eta_m + 1.0)) - 1.0,
        1.0 - (2.0 * (1.0 - u)) ** (1.0 / (eta_m + 1.0)),
    )
    out[mask] = np.clip(out[mask] + delta[mask], 0.0, 1.0)
    return out


class NSGA2Optimizer:
    """Constrained multi-objective NSGA-II operating in normalized unit cube ``[0, 1]^D``."""

    def __init__(self, space: DesignSpace, config: NSGA2Config | None = None) -> None:
        self.space = space
        self.cfg = config or NSGA2Config()

    def _select_next_generation(
        self,
        pop: np.ndarray,
        objs: np.ndarray,
        cvs: np.ndarray,
        target_size: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        fronts = fast_non_dominated_sort(objs, cvs)
        chosen: list[int] = []
        ranks = np.zeros(target_size, dtype=np.int64)
        crowds = np.zeros(target_size, dtype=np.float64)

        for rank_idx, front in enumerate(fronts):
            cd = crowding_distance(objs, front)
            if len(chosen) + len(front) <= target_size:
                for local_i, idx in enumerate(front):
                    pos = len(chosen)
                    chosen.append(idx)
                    ranks[pos] = rank_idx
                    crowds[pos] = cd[local_i]
            else:
                need = target_size - len(chosen)
                order = np.argsort(-cd)[:need]
                for local_i in order:
                    pos = len(chosen)
                    chosen.append(front[int(local_i)])
                    ranks[pos] = rank_idx
                    crowds[pos] = cd[int(local_i)]
                break

        idx_arr = np.asarray(chosen, dtype=np.int64)
        return pop[idx_arr], objs[idx_arr], cvs[idx_arr], ranks, crowds

    def optimize(
        self,
        evaluate_batch: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
        *,
        init_unit: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run NSGA-II using a vectorized evaluator ``u: (N, D) -> (objs_min: (N, M), cvs: (N,))``.

        Returns final population ``(pop_unit, objs_min, cvs)``.
        """
        rng = np.random.default_rng(self.cfg.seed)
        pop_size = int(self.cfg.pop_size)
        mut_prob = (
            float(self.cfg.mutation_prob)
            if self.cfg.mutation_prob is not None
            else 1.0 / max(self.space.dim, 1)
        )

        if init_unit is not None and init_unit.shape[0] >= pop_size:
            pop = np.clip(init_unit[:pop_size], 0.0, 1.0).copy()
        elif init_unit is not None and init_unit.shape[0] > 0:
            extra = self.space.sample_unit(pop_size - init_unit.shape[0], method="lhs", seed=self.cfg.seed)
            pop = np.vstack([np.clip(init_unit, 0.0, 1.0), extra])
        else:
            pop = self.space.sample_unit(pop_size, method="lhs", seed=self.cfg.seed)

        objs, cvs = evaluate_batch(pop)
        pop, objs, cvs, ranks, crowds = self._select_next_generation(pop, objs, cvs, pop_size)

        for _ in range(self.cfg.generations):
            offspring: list[np.ndarray] = []
            while len(offspring) < pop_size:
                # Binary tournament selection
                i1, i2 = int(rng.integers(0, pop_size)), int(rng.integers(0, pop_size))
                p1 = pop[i1] if (ranks[i1] < ranks[i2] or (ranks[i1] == ranks[i2] and crowds[i1] > crowds[i2])) else pop[i2]
                j1, j2 = int(rng.integers(0, pop_size)), int(rng.integers(0, pop_size))
                p2 = pop[j1] if (ranks[j1] < ranks[j2] or (ranks[j1] == ranks[j2] and crowds[j1] > crowds[j2])) else pop[j2]

                if rng.uniform() < self.cfg.crossover_prob:
                    c1, c2 = _sbx_crossover(p1, p2, self.cfg.eta_c, rng)
                else:
                    c1, c2 = p1.copy(), p2.copy()
                offspring.append(_poly_mutation(c1, mut_prob, self.cfg.eta_m, rng))
                if len(offspring) < pop_size:
                    offspring.append(_poly_mutation(c2, mut_prob, self.cfg.eta_m, rng))

            off_arr = np.asarray(offspring, dtype=np.float64)
            off_objs, off_cvs = evaluate_batch(off_arr)
            comb_pop = np.vstack([pop, off_arr])
            comb_objs = np.vstack([objs, off_objs])
            comb_cvs = np.concatenate([cvs, off_cvs])
            pop, objs, cvs, ranks, crowds = self._select_next_generation(
                comb_pop, comb_objs, comb_cvs, pop_size
            )

        return pop, objs, cvs


def _farthest_point_select(
    candidates: np.ndarray,
    existing: np.ndarray,
    k: int,
    scores: np.ndarray | None = None,
) -> list[int]:
    """Greedy maximin diversity (optionally weighted by acquisition score) to prevent batch clumping."""
    n = candidates.shape[0]
    if n == 0 or k <= 0:
        return []
    k = min(k, n)
    selected: list[int] = []
    chosen_mask = np.zeros(n, dtype=bool)
    pool_existing = existing.copy() if existing.size > 0 else np.zeros((0, candidates.shape[1]))

    if scores is not None:
        s_norm = (scores - scores.min()) / max(float(scores.max() - scores.min()), 1.0e-9)
    else:
        s_norm = np.ones(n, dtype=np.float64)

    for _ in range(k):
        if pool_existing.shape[0] == 0:
            dist_min = np.ones(n, dtype=np.float64)
        else:
            dists = np.linalg.norm(candidates[:, None, :] - pool_existing[None, :, :], axis=-1)
            dist_min = dists.min(axis=1)
        d_norm = dist_min / max(float(dist_min.max()), 1.0e-9)
        acq = 0.55 * s_norm + 0.45 * d_norm
        acq[chosen_mask] = -np.inf
        best = int(np.argmax(acq))
        selected.append(best)
        chosen_mask[best] = True
        pool_existing = np.vstack([pool_existing, candidates[best : best + 1]])
    return selected


def propose_active_learning_wave(
    space: DesignSpace,
    existing_unit: np.ndarray,
    surrogate_predict: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    batch_size: int = 32,
    exploit_fraction: float = 0.6,
    nsga_config: NSGA2Config | None = None,
    exploration_pool_size: int = 2048,
    seed: int = 42,
) -> list[dict[str, object]]:
    """Propose the next parallel GCP evaluation wave combining Pareto exploitation & uncertainty exploration.

    Args:
        space: Thruster MDO ``DesignSpace``.
        existing_unit: ``(N_done, D)`` already evaluated designs in ``[0, 1]^D``.
        surrogate_predict: Callable taking ``u: (N, D)`` and returning
            ``(objs_min: (N, M), cvs: (N,), uncertainty: (N,))``.
        batch_size: Number of new designs to propose for the next GCP wave.
        exploit_fraction: Fraction drawn from surrogate NSGA-II Pareto front (rest from high-uncertainty pool).
    """
    n_exploit = int(round(batch_size * exploit_fraction))
    n_explore = max(batch_size - n_exploit, 0)

    def _eval_for_nsga(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        objs_m, cvs_m, _ = surrogate_predict(u)
        return objs_m, cvs_m

    opt = NSGA2Optimizer(space, nsga_config or NSGA2Config(pop_size=max(64, n_exploit * 2), generations=35, seed=seed))
    pop_u, pop_objs, pop_cvs = opt.optimize(_eval_for_nsga, init_unit=existing_unit if existing_unit.size else None)
    fronts = fast_non_dominated_sort(pop_objs, pop_cvs)
    pareto_idx = fronts[0] if fronts else list(range(pop_u.shape[0]))
    pareto_u = pop_u[pareto_idx]
    _, _, pareto_unc = surrogate_predict(pareto_u)

    pick_exp_idx = _farthest_point_select(pareto_u, existing_unit, n_exploit, scores=pareto_unc)
    chosen_exploit = pareto_u[pick_exp_idx]

    # Exploration slice: dense Sobol candidate pool scored by surrogate uncertainty + maximin distance
    all_so_far = (
        np.vstack([existing_unit, chosen_exploit])
        if existing_unit.size > 0
        else chosen_exploit.copy()
    )
    cand_pool = space.sample_unit(exploration_pool_size, method="sobol", seed=seed + 7919)
    _, _, pool_unc = surrogate_predict(cand_pool)
    pick_unc_idx = _farthest_point_select(cand_pool, all_so_far, n_explore, scores=pool_unc)
    chosen_explore = cand_pool[pick_unc_idx]

    proposals: list[dict[str, object]] = []
    for row in chosen_exploit:
        proposals.append({"source": "pareto_exploit", "unit": row.tolist(), "params": space.decode_vector(row)})
    for row in chosen_explore:
        proposals.append({"source": "uncertainty_explore", "unit": row.tolist(), "params": space.decode_vector(row)})
    return proposals
