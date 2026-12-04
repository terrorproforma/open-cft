#!/usr/bin/env python3
"""Plan Stage 1 (DoE) or Stage 2 (Surrogate-Assisted Active Learning) MDO campaign waves.

Examples:
  # Stage 1: Generate 64-design Sobol DoE plan for NSTAR GIT ion optics (tier0)
  python MDO/scripts/plan_campaign.py \\
      --problem git_optics --campaign-id git_tier0_v1 --fidelity tier0 \\
      --stage doe --n 64 --doe-method sobol --seed 42 \\
      --output MDO/campaigns/git_tier0_v1/plan.json

  # Stage 2: Propose 32 active-learning designs (60% NSGA-II Pareto + 40% uncertainty)
  python MDO/scripts/plan_campaign.py \\
      --problem git_optics --stage active-learning --n 32 \\
      --existing-dir MDO/campaigns/git_tier0_v1 --exploit-fraction 0.6 \\
      --output MDO/campaigns/git_tier0_v1/plan.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

MDO_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = MDO_ROOT.parent
for _p in (MDO_ROOT, REPO_ROOT / "modern" / "src", REPO_ROOT / "modern"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core.ledger import CampaignLedger  # noqa: E402
from core.optimizer import NSGA2Config, propose_active_learning_wave  # noqa: E402
from core.space import DesignSpace  # noqa: E402
from problems.registry import ThrusterMDOProblem, available_problems, get_problem  # noqa: E402

SCHEMA_VERSION = 1


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _format_design_id(wave: int, idx: int) -> str:
    return f"w{wave:02d}_d{idx:04d}"


def _matern32_kernel(dists: np.ndarray, lengthscale: float) -> np.ndarray:
    scaled = math.sqrt(3.0) * (dists / max(lengthscale, 1.0e-6))
    return (1.0 + scaled) * np.exp(-scaled)


def fit_rbf_knn_surrogate(
    x_train: np.ndarray,
    y_objs_min: np.ndarray,
    y_cvs: np.ndarray,
    *,
    ridge: float = 1.0e-4,
    knn_k: int = 3,
) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Fit a fast pure-NumPy multi-output Matérn-3/2 RBF + kNN uncertainty predictor.

    Args:
        x_train: ``(N, D)`` evaluated designs in normalized ``[0, 1]^D`` coordinates.
        y_objs_min: ``(N, M)`` objective matrix in minimization convention.
        y_cvs: ``(N,)`` non-negative constraint violations.

    Returns:
        Callable mapping ``u: (B, D)`` -> ``(objs_min: (B, M), cvs: (B,), uncertainty: (B,))``.
    """
    x_tr = np.asarray(x_train, dtype=np.float64)
    y_obj = np.asarray(y_objs_min, dtype=np.float64)
    y_cv = np.asarray(y_cvs, dtype=np.float64).reshape(-1, 1)

    n_train, dim = x_tr.shape
    n_obj = y_obj.shape[1]
    if n_train < 2:
        raise ValueError(f"Need at least 2 completed designs to fit surrogate, got {n_train}")

    y_all = np.hstack([y_obj, y_cv])  # (N, M + 1)
    y_mean = np.mean(y_all, axis=0)
    y_std = np.std(y_all, axis=0)
    y_std = np.where(y_std > 1.0e-8, y_std, 1.0)
    y_norm = (y_all - y_mean[None, :]) / y_std[None, :]

    # Adaptive lengthscale from median nearest-neighbor distance in [0, 1]^D
    diff_tr = x_tr[:, None, :] - x_tr[None, :, :]
    dist_tr = np.linalg.norm(diff_tr, axis=-1)
    dist_nn = dist_tr.copy()
    np.fill_diagonal(dist_nn, np.inf)
    med_nn = float(np.median(np.min(dist_nn, axis=1)))
    lengthscale = float(np.clip(max(med_nn * 1.5, 0.20 * math.sqrt(dim)), 0.15, 2.5))

    k_mat = _matern32_kernel(dist_tr, lengthscale)
    k_reg = k_mat + float(ridge) * np.eye(n_train, dtype=np.float64)

    try:
        weights = np.linalg.solve(k_reg, y_norm)
        k_inv = np.linalg.inv(k_reg)
    except np.linalg.LinAlgError:
        weights, *_ = np.linalg.lstsq(k_reg, y_norm, rcond=None)
        k_inv = np.linalg.pinv(k_reg)

    k_eff = min(max(1, int(knn_k)), n_train)

    def _predict(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q = np.asarray(u, dtype=np.float64)
        if q.ndim == 1:
            q = q[None, :]
        dists = np.linalg.norm(q[:, None, :] - x_tr[None, :, :], axis=-1)  # (B, N)
        k_q = _matern32_kernel(dists, lengthscale)  # (B, N)

        pred_norm = k_q @ weights  # (B, M + 1)
        pred_raw = pred_norm * y_std[None, :] + y_mean[None, :]
        pred_objs = pred_raw[:, :n_obj]
        pred_cvs = np.maximum(pred_raw[:, n_obj], 0.0)

        # GP/RBF posterior variance proxy: 1 - k^T (K + lambda I)^-1 k
        quad = np.einsum("bi,ij,bj->b", k_q, k_inv, k_q)
        gp_std = np.sqrt(np.clip(1.0 - quad, 0.0, 1.0))

        # kNN distance + local target spread across nearest evaluated designs
        if k_eff < n_train:
            nn_idx = np.argpartition(dists, kth=k_eff - 1, axis=1)[:, :k_eff]
        else:
            nn_idx = np.broadcast_to(np.arange(n_train)[None, :], (q.shape[0], n_train))
        row_idx = np.arange(q.shape[0])[:, None]
        knn_dist = np.mean(dists[row_idx, nn_idx], axis=1) / max(math.sqrt(dim), 1.0)
        nn_targets = y_norm[nn_idx]  # (B, k_eff, M + 1)
        local_spread = np.mean(np.std(nn_targets, axis=1), axis=1) if k_eff > 1 else np.zeros(q.shape[0])

        uncertainty = 0.50 * gp_std + 0.35 * knn_dist + 0.15 * np.tanh(local_spread)
        return pred_objs, pred_cvs, uncertainty

    return _predict


def _try_load_pytorch_surrogate(
    ckpt_path: Path,
    space: DesignSpace,
    x_train: np.ndarray,
    y_objs_min: np.ndarray,
    y_cvs: np.ndarray,
) -> tuple[Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]], str]:
    """Optionally load a PyTorch surrogate checkpoint from ``surrogate-models/``.

    Falls back gracefully to ``fit_rbf_knn_surrogate`` if the checkpoint does not expose
    a direct point-to-objective predictor (e.g., field-only checkpoints requiring 2D grids).
    """
    rbf_fallback = fit_rbf_knn_surrogate(x_train, y_objs_min, y_cvs)
    try:
        import torch
    except ImportError:
        print("[plan_campaign] PyTorch unavailable; using pure-NumPy RBF+kNN surrogate.", file=sys.stderr)
        return rbf_fallback, "rbf_knn_fallback(no_torch)"

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Surrogate checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    obj_names = [o.name for o in space.objectives]

    # Case 1: Checkpoint directly contains a callable nn.Module under 'model' or is itself a Module
    model = ckpt.get("model") if isinstance(ckpt, dict) else ckpt
    if isinstance(model, torch.nn.Module):
        model.eval()
        param_mean = ckpt.get("param_mean") if isinstance(ckpt, dict) else None
        param_std = ckpt.get("param_std") if isinstance(ckpt, dict) else None
        obj_mean = ckpt.get("obj_mean") if isinstance(ckpt, dict) else None
        obj_std = ckpt.get("obj_std") if isinstance(ckpt, dict) else None

        # Verify whether this module accepts 1D global parameter vectors (B, D)
        try:
            test_in = torch.from_numpy(x_train[:2].astype(np.float32))
            if param_mean is not None and param_std is not None:
                pm = torch.as_tensor(param_mean, dtype=torch.float32)
                ps = torch.as_tensor(param_std, dtype=torch.float32).clamp_min(1.0e-6)
                test_in = (test_in - pm) / ps
            with torch.no_grad():
                test_out = model(test_in)
            if isinstance(test_out, dict) and "objectives" in test_out:
                out_t = test_out["objectives"]
            elif isinstance(test_out, (tuple, list)):
                out_t = test_out[0]
            else:
                out_t = test_out
            if isinstance(out_t, torch.Tensor) and out_t.ndim == 2 and out_t.shape[1] >= len(obj_names):
                senses = np.array([-1.0 if o.sense == "maximize" else 1.0 for o in space.objectives], dtype=np.float64)

                def _torch_predict(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                    _, rbf_cvs, rbf_unc = rbf_fallback(u)
                    arr = np.asarray(u, dtype=np.float32)
                    if arr.ndim == 1:
                        arr = arr[None, :]
                    x_t = torch.from_numpy(arr)
                    if param_mean is not None and param_std is not None:
                        pm = torch.as_tensor(param_mean, dtype=torch.float32)
                        ps = torch.as_tensor(param_std, dtype=torch.float32).clamp_min(1.0e-6)
                        x_t = (x_t - pm) / ps
                    with torch.no_grad():
                        raw = model(x_t)
                    if isinstance(raw, dict) and "objectives" in raw:
                        pred_t = raw["objectives"]
                    elif isinstance(raw, (tuple, list)):
                        pred_t = raw[0]
                    else:
                        pred_t = raw
                    if obj_mean is not None and obj_std is not None:
                        om = torch.as_tensor(obj_mean, dtype=torch.float32)
                        os_ = torch.as_tensor(obj_std, dtype=torch.float32)
                        pred_t = pred_t * os_ + om
                    pred_np = pred_t.detach().cpu().numpy().astype(np.float64)
                    objs_min = pred_np[:, : len(obj_names)] * senses[None, :]
                    return objs_min, rbf_cvs, rbf_unc

                return _torch_predict, f"pytorch_ckpt:{ckpt_path.name}"
        except Exception as exc:
            print(
                f"[plan_campaign] PyTorch checkpoint {ckpt_path.name} requires 2D grid inputs ({exc}); "
                "using pure-NumPy RBF+kNN predictor on completed ledger records.",
                file=sys.stderr,
            )

    else:
        print(
            f"[plan_campaign] Checkpoint {ckpt_path.name} stores state_dict without standalone vector predictor; "
            "using pure-NumPy RBF+kNN predictor on completed ledger records.",
            file=sys.stderr,
        )

    return rbf_fallback, f"rbf_knn_fallback({ckpt_path.name})"


def build_doe_plan(
    problem: ThrusterMDOProblem,
    *,
    campaign_id: str,
    fidelity: str,
    n: int,
    doe_method: str = "sobol",
    seed: int = 42,
    include_nominal: bool = True,
) -> dict[str, Any]:
    """Generate a canonical Wave-0 space-filling DoE ``plan.json`` dictionary."""
    if n <= 0:
        raise ValueError(f"--n must be positive, got {n}")
    nominal_arg = problem.nominal if include_nominal else None
    sampled = problem.space.sample_designs(
        n,
        method=doe_method,  # type: ignore[arg-type]
        seed=seed,
        include_nominal=nominal_arg,
    )
    designs: list[dict[str, Any]] = []
    for idx, params in enumerate(sampled):
        src = "nominal" if (include_nominal and idx == 0) else doe_method
        designs.append(
            {
                "design_id": _format_design_id(0, idx),
                "wave": 0,
                "source": src,
                "seed": int(seed + idx),
                "params": params,
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "campaign_id": campaign_id,
        "problem": problem.name,
        "fidelity": fidelity,
        "wave": 0,
        "stage": "doe",
        "created_at_utc": _utc_now_iso(),
        "doe_method": doe_method,
        "seed": int(seed),
        "include_nominal": bool(include_nominal),
        "space": problem.space.to_dict(),
        "waves": [
            {
                "wave": 0,
                "stage": "doe",
                "count": len(designs),
                "doe_method": doe_method,
                "include_nominal": bool(include_nominal),
                "seed": int(seed),
                "created_at_utc": _utc_now_iso(),
            }
        ],
        "designs": designs,
    }


def build_active_learning_plan(
    problem: ThrusterMDOProblem,
    *,
    existing_dir: Path,
    campaign_id: str | None,
    fidelity: str | None,
    n: int,
    exploit_fraction: float = 0.6,
    seed: int = 42,
    surrogate_ckpt: Path | None = None,
) -> dict[str, Any]:
    """Fit a surrogate on completed results in ``existing_dir`` and append a new active-learning wave."""
    if n <= 0:
        raise ValueError(f"--n must be positive, got {n}")
    if not (0.0 <= exploit_fraction <= 1.0):
        raise ValueError(f"--exploit-fraction must be in [0, 1], got {exploit_fraction}")

    existing_plan_path = existing_dir / "plan.json"
    existing_plan: dict[str, Any] = {}
    if existing_plan_path.is_file():
        existing_plan = json.loads(existing_plan_path.read_text(encoding="utf-8"))

    ledger = CampaignLedger(existing_dir)
    rows = ledger.load_all()
    ok_rows = [
        r
        for r in rows
        if r.get("status") == "ok" and r.get("params") and r.get("objectives")
    ]
    if len(ok_rows) < 2:
        raise ValueError(
            f"Active learning requires at least 2 completed 'ok' results in {existing_dir / 'results'}, "
            f"found {len(ok_rows)}. Run Stage 1 DoE first."
        )

    # Encode training dataset
    x_list: list[np.ndarray] = []
    y_obj_list: list[np.ndarray] = []
    y_cv_list: list[float] = []
    for r in ok_rows:
        x_list.append(problem.space.encode_dict(r["params"]))
        y_obj_list.append(problem.space.objectives_to_minimization(r["objectives"]))
        if "constraint_violation" in r:
            y_cv_list.append(float(r["constraint_violation"]))
        else:
            y_cv_list.append(problem.space.total_constraint_violation(r.get("constraints", {})))

    x_train = np.asarray(x_list, dtype=np.float64)
    y_objs_min = np.asarray(y_obj_list, dtype=np.float64)
    y_cvs = np.asarray(y_cv_list, dtype=np.float64)

    # Include any already-planned (possibly pending) designs in existing_unit to avoid proposing duplicates
    existing_designs: list[dict[str, Any]] = list(existing_plan.get("designs", []))
    existing_ids: set[str] = {str(d["design_id"]) for d in existing_designs if "design_id" in d}
    existing_ids.update(str(r["design_id"]) for r in rows if "design_id" in r)

    # If no prior plan.json existed, preserve completed records as wave-0 entries
    if not existing_designs:
        for r in rows:
            existing_designs.append(
                {
                    "design_id": r["design_id"],
                    "wave": 0,
                    "source": "imported",
                    "seed": int(seed),
                    "params": r.get("params", {}),
                }
            )

    all_unit_list = list(x_list)
    for d in existing_designs:
        if d.get("params"):
            try:
                all_unit_list.append(problem.space.encode_dict(d["params"]))
            except (KeyError, ValueError):
                pass
    existing_unit = np.asarray(all_unit_list, dtype=np.float64)

    # Determine next wave number
    prev_waves = [int(d.get("wave", 0)) for d in existing_designs]
    if "wave" in existing_plan:
        prev_waves.append(int(existing_plan["wave"]))
    next_wave = (max(prev_waves) + 1) if prev_waves else 1

    # Fit surrogate predictor
    if surrogate_ckpt is not None:
        predictor, surrogate_backend = _try_load_pytorch_surrogate(
            surrogate_ckpt, problem.space, x_train, y_objs_min, y_cvs
        )
    else:
        predictor = fit_rbf_knn_surrogate(x_train, y_objs_min, y_cvs)
        surrogate_backend = "rbf_matern32_knn"

    n_exploit_target = int(round(n * exploit_fraction))
    nsga_cfg = NSGA2Config(
        pop_size=max(64, n_exploit_target * 2),
        generations=35,
        seed=int(seed + next_wave * 97),
    )
    proposals = propose_active_learning_wave(
        problem.space,
        existing_unit,
        predictor,
        batch_size=n,
        exploit_fraction=exploit_fraction,
        nsga_config=nsga_cfg,
        seed=int(seed + next_wave * 101),
    )

    # Assign strictly unique w{wave:02d}_d{idx:04d} IDs
    new_designs: list[dict[str, Any]] = []
    idx_counter = 0
    for prop in proposals:
        while _format_design_id(next_wave, idx_counter) in existing_ids:
            idx_counter += 1
        did = _format_design_id(next_wave, idx_counter)
        existing_ids.add(did)
        idx_counter += 1
        new_designs.append(
            {
                "design_id": did,
                "wave": next_wave,
                "source": str(prop["source"]),
                "seed": int(seed + next_wave * 10000 + len(new_designs)),
                "params": dict(prop["params"]),  # type: ignore[arg-type]
            }
        )

    resolved_campaign_id = campaign_id or str(existing_plan.get("campaign_id") or existing_dir.name)
    resolved_fidelity = fidelity or str(existing_plan.get("fidelity") or ok_rows[0].get("fidelity") or "tier0")
    wave_history = list(existing_plan.get("waves", []))
    wave_history.append(
        {
            "wave": next_wave,
            "stage": "active-learning",
            "count": len(new_designs),
            "n_exploit": sum(1 for d in new_designs if d["source"] == "pareto_exploit"),
            "n_explore": sum(1 for d in new_designs if d["source"] == "uncertainty_explore"),
            "exploit_fraction": float(exploit_fraction),
            "trained_on_ok": len(ok_rows),
            "surrogate_backend": surrogate_backend,
            "seed": int(seed),
            "created_at_utc": _utc_now_iso(),
        }
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "campaign_id": resolved_campaign_id,
        "problem": problem.name,
        "fidelity": resolved_fidelity,
        "wave": next_wave,
        "stage": "active-learning",
        "created_at_utc": existing_plan.get("created_at_utc", _utc_now_iso()),
        "updated_at_utc": _utc_now_iso(),
        "seed": int(seed),
        "surrogate_backend": surrogate_backend,
        "space": problem.space.to_dict(),
        "waves": wave_history,
        "designs": existing_designs + new_designs,
    }


def _infer_problem_name(existing_dir: Path) -> str | None:
    plan_p = existing_dir / "plan.json"
    if plan_p.is_file():
        data = json.loads(plan_p.read_text(encoding="utf-8"))
        if data.get("problem"):
            return str(data["problem"])
    rows = CampaignLedger(existing_dir).load_all()
    for r in rows:
        if r.get("problem"):
            return str(r["problem"])
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Stage 1 DoE or Stage 2 Surrogate-Assisted Active-Learning MDO campaign plans."
    )
    parser.add_argument(
        "--problem",
        choices=available_problems(),
        default=None,
        help="Thruster MDO problem name (required for --stage doe; auto-inferred from --existing-dir if omitted).",
    )
    parser.add_argument(
        "--campaign-id",
        type=str,
        default=None,
        help="Campaign identifier (auto-generated for DoE or inherited from --existing-dir if omitted).",
    )
    parser.add_argument(
        "--fidelity",
        choices=("quick", "tier0", "tier1"),
        default=None,
        help="GraPHIC simulation fidelity preset (default: tier0 for DoE, inherited for active-learning).",
    )
    parser.add_argument(
        "--stage",
        choices=("doe", "active-learning"),
        default="doe",
        help="Campaign planning stage: 'doe' (Wave 0) or 'active-learning' (Wave >= 1).",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=32,
        help="Number of new designs to generate in this wave (default: 32).",
    )
    parser.add_argument(
        "--doe-method",
        choices=("sobol", "lhs", "halton"),
        default="sobol",
        help="Space-filling DoE sampling method for --stage doe (default: sobol).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base deterministic RNG seed (default: 42).")
    parser.add_argument(
        "--include-nominal",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pin the problem's nominal baseline thruster at index 0 for Wave 0 DoE (default: True).",
    )
    parser.add_argument(
        "--existing-dir",
        type=str,
        default=None,
        help="Existing campaign directory containing completed results/ (required for --stage active-learning).",
    )
    parser.add_argument(
        "--exploit-fraction",
        type=float,
        default=0.6,
        help="Fraction of active-learning batch drawn from NSGA-II Pareto exploitation (default: 0.6).",
    )
    parser.add_argument(
        "--surrogate-ckpt",
        type=str,
        default=None,
        help="Optional PyTorch surrogate checkpoint from surrogate-models/ for active-learning scoring.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for plan.json (default: <existing-dir>/plan.json or MDO/campaigns/<campaign_id>/plan.json).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.stage == "doe":
        if not args.problem:
            raise SystemExit("error: --problem is required when --stage doe")
        problem = get_problem(args.problem)
        fidelity = args.fidelity or "tier0"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        campaign_id = args.campaign_id or f"{problem.name}_{fidelity}_{stamp}"
        plan = build_doe_plan(
            problem,
            campaign_id=campaign_id,
            fidelity=fidelity,
            n=args.n,
            doe_method=args.doe_method,
            seed=args.seed,
            include_nominal=bool(args.include_nominal),
        )
        out_path = Path(args.output) if args.output else (MDO_ROOT / "campaigns" / campaign_id / "plan.json")
    else:
        if not args.existing_dir:
            raise SystemExit("error: --existing-dir is required when --stage active-learning")
        existing_dir = Path(args.existing_dir)
        problem_name = args.problem or _infer_problem_name(existing_dir)
        if not problem_name:
            raise SystemExit(
                f"error: could not infer --problem from {existing_dir}; pass --problem explicitly."
            )
        problem = get_problem(problem_name)
        ckpt_path = Path(args.surrogate_ckpt) if args.surrogate_ckpt else None
        plan = build_active_learning_plan(
            problem,
            existing_dir=existing_dir,
            campaign_id=args.campaign_id,
            fidelity=args.fidelity,
            n=args.n,
            exploit_fraction=args.exploit_fraction,
            seed=args.seed,
            surrogate_ckpt=ckpt_path,
        )
        out_path = Path(args.output) if args.output else (existing_dir / "plan.json")

    _atomic_write_json(out_path, plan)

    wave = int(plan["wave"])
    wave_designs = [d for d in plan["designs"] if int(d.get("wave", 0)) == wave]
    print(
        f"[plan_campaign] Wrote {out_path} | campaign={plan['campaign_id']} "
        f"problem={plan['problem']} fidelity={plan['fidelity']} stage={plan['stage']} "
        f"wave={wave} (+{len(wave_designs)} designs, total={len(plan['designs'])})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
