"""Automated verification suite for GraPHIC MDO framework, GCP sharding, viewer snapshots, and surrogate handoff."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MDO_ROOT = REPO_ROOT / "MDO"
for p in (MDO_ROOT, REPO_ROOT / "modern" / "src", REPO_ROOT / "modern"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from core.evaluator import EvaluationResult  # noqa: E402
from core.ledger import CampaignLedger, export_surrogate_dataset_manifest  # noqa: E402
from core.optimizer import NSGA2Config, NSGA2Optimizer, propose_active_learning_wave  # noqa: E402
from core.pareto import (  # noqa: E402
    crowding_distance,
    fast_non_dominated_sort,
    hypervolume_mc,
    pareto_front_indices,
)
from core.space import ConstraintSpec, DesignSpace, DesignVariable, ObjectiveSpec  # noqa: E402
from gcp.campaign_launcher import build_code_tarball, submit_campaign  # noqa: E402
from gcp.worker import build_preview_payload, run_shard  # noqa: E402
from problems.registry import available_problems, get_problem  # noqa: E402


def test_design_space_sampling_and_roundtrip() -> None:
    space = DesignSpace(
        name="toy",
        variables=(
            DesignVariable("x_lin", 10.0, 20.0, "linear"),
            DesignVariable("x_log", 1.0e15, 1.0e17, "log"),
            DesignVariable("x_cat", scale="choice", choices=("Ar", "Kr", "Xe")),
        ),
        objectives=(
            ObjectiveSpec("thrust", "maximize", ref_worst=0.0),
            ObjectiveSpec("erosion", "minimize", ref_worst=1.0),
        ),
        constraints=(ConstraintSpec("margin", upper=-5.0),),
    )
    for method in ("sobol", "lhs", "halton"):
        u = space.sample_unit(16, method=method, seed=42)
        assert u.shape == (16, 3)
        assert np.all((u >= 0.0) & (u <= 1.0))

    designs = space.sample_designs(8, method="sobol", include_nominal={"x_lin": 15.0, "x_log": 1.0e16, "x_cat": "Xe"})
    assert len(designs) == 8
    assert designs[0]["x_cat"] == "Xe"
    enc = space.encode_dict(designs[0])
    dec = space.decode_vector(enc)
    assert dec["x_lin"] == pytest.approx(15.0, rel=1e-5)
    assert dec["x_log"] == pytest.approx(1.0e16, rel=1e-5)
    assert dec["x_cat"] == "Xe"

    assert space.total_constraint_violation({"margin": -10.0}) == 0.0
    assert space.total_constraint_violation({"margin": 5.0}) > 0.0


def test_pareto_sorting_crowding_and_hypervolume() -> None:
    # Two-objective minimization: (0.1, 0.9), (0.5, 0.5), (0.9, 0.1) are Pareto optimal;
    # (0.6, 0.6) is dominated; (0.01, 0.01) is infeasible (cv > 0) so ranked after feasible!
    objs = np.array(
        [
            [0.1, 0.9],
            [0.5, 0.5],
            [0.9, 0.1],
            [0.6, 0.6],
            [0.01, 0.01],
        ],
        dtype=np.float64,
    )
    cvs = np.array([0.0, 0.0, 0.0, 0.0, 0.5], dtype=np.float64)
    fronts = fast_non_dominated_sort(objs, cvs)
    assert set(fronts[0]) == {0, 1, 2}
    assert fronts[1] == [3]
    assert fronts[2] == [4]

    cd = crowding_distance(objs, fronts[0])
    assert np.isinf(cd).sum() >= 2
    assert pareto_front_indices(objs, cvs) == fronts[0]

    hv = hypervolume_mc(objs, np.array([1.0, 1.0]), constraint_violations=cvs, n_samples=15000, seed=7)
    # Exact dominated area for {(0.1,0.9), (0.5,0.5), (0.9,0.1)} inside [0,1]^2 is 0.04 + 0.20 + 0.09 = 0.33
    assert abs(hv - 0.33) < 0.02


def test_nsga2_and_active_learning_wave() -> None:
    space = DesignSpace(
        name="zdt1_like",
        variables=tuple(DesignVariable(f"x{i}", 0.0, 1.0, "linear") for i in range(4)),
        objectives=(
            ObjectiveSpec("f1", "minimize", ref_worst=1.5),
            ObjectiveSpec("f2", "minimize", ref_worst=2.0),
        ),
    )

    def _surrogate(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        f1 = u[:, 0]
        g = 1.0 + 3.0 * np.mean(u[:, 1:], axis=1)
        f2 = g * (1.0 - np.sqrt(np.clip(f1 / g, 0.0, 1.0)))
        objs = np.stack([f1, f2], axis=1)
        cvs = np.zeros(u.shape[0], dtype=np.float64)
        unc = np.linalg.norm(u - 0.5, axis=1)
        return objs, cvs, unc

    opt = NSGA2Optimizer(space, NSGA2Config(pop_size=32, generations=15, seed=11))
    pop_u, pop_objs, pop_cvs = opt.optimize(lambda u: _surrogate(u)[:2])
    assert pop_u.shape == (32, 4)
    assert len(pareto_front_indices(pop_objs, pop_cvs)) >= 5

    existing = space.sample_unit(12, method="lhs", seed=5)
    proposals = propose_active_learning_wave(
        space,
        existing,
        _surrogate,
        batch_size=10,
        exploit_fraction=0.6,
        seed=9,
    )
    assert len(proposals) == 10
    sources = [p["source"] for p in proposals]
    assert sources.count("pareto_exploit") == 6
    assert sources.count("uncertainty_explore") == 4


def test_problem_registry_spaces() -> None:
    probs = available_problems()
    assert set(probs) == {"git_optics", "magnetic_nozzle", "spt100"}
    for name in probs:
        prob = get_problem(name)
        assert prob.space.dim >= 6
        assert len(prob.space.objectives) >= 4
        # Ensure nominal design encodes & decodes cleanly
        u = prob.space.encode_dict(prob.nominal)
        assert u.shape == (prob.space.dim,)


def test_gcp_dryrun_submit_and_tarball(tmp_path: Path) -> None:
    prob = get_problem("git_optics")
    designs = prob.space.sample_designs(8, method="sobol", include_nominal=prob.nominal, seed=1)
    plan = {
        "schema_version": 1,
        "campaign_id": "test_dryrun_git",
        "problem": "git_optics",
        "fidelity": "tier0",
        "wave": 0,
        "stage": "doe",
        "space": prob.space.to_dict(),
        "designs": [
            {"design_id": f"w00_d{i:04d}", "wave": 0, "source": "nominal" if i == 0 else "sobol", "seed": 100 + i, "params": p}
            for i, p in enumerate(designs)
        ],
    }
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"

    import argparse

    manifest = submit_campaign(
        argparse.Namespace(
            plan=str(plan_path),
            gpu="a100",
            shards=4,
            region="us-central1",
            timeout_s=3600,
            dry_run=True,
            manifest=str(manifest_path),
            device="cuda",
            resume=False,
        )
    )
    assert manifest["dry_run"] is True
    assert len(manifest["jobs"]) == 4
    assert manifest_path.is_file()
    spec0 = manifest["jobs"][0]["spec"]
    assert spec0["scheduling"]["strategy"] == "SPOT"
    assert spec0["scheduling"]["disableRetries"] is True

    tar_path = tmp_path / "bundle.tar.gz"
    files = build_code_tarball(tar_path)
    assert len(files) > 50 and tar_path.stat().st_size > 10_000


def test_worker_preemption_resume_and_viewer_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prob = get_problem("git_optics")
    designs = prob.space.sample_designs(4, method="lhs", include_nominal=prob.nominal, seed=3)
    plan = {
        "schema_version": 1,
        "campaign_id": "test_worker_resume",
        "problem": "git_optics",
        "fidelity": "quick",
        "wave": 0,
        "stage": "doe",
        "space": prob.space.to_dict(),
        "designs": [
            {"design_id": f"w00_d{i:04d}", "wave": 0, "source": "lhs", "seed": 42 + i, "params": p}
            for i, p in enumerate(designs)
        ],
    }
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")

    eval_calls: list[str] = []

    class _FakeProb:
        name = "git_optics"
        space = prob.space

        def evaluate(self, design_id, params, *, fidelity="quick", device="cpu", seed=42):
            eval_calls.append(design_id)
            nr, nz = 16, 24
            ep = {
                "grid_inputs": np.random.randn(11, nr, nz).astype(np.float32),
                "plasma_mask": np.ones((1, nr, nz), dtype=np.float32),
                "target_fields": np.random.randn(6, nr, nz).astype(np.float32),
                "global_params": np.zeros(8, dtype=np.float32),
                "target_objectives": np.array([50.0, 38.0, 12.0, 0.02, -55.0, 0.05], dtype=np.float32),
            }
            return EvaluationResult(
                design_id=design_id,
                problem="git_optics",
                fidelity=fidelity,
                params=params,
                objectives={
                    "thruster_thrust_mn": 50.0 + len(eval_calls),
                    "exit_v_iz_kms": 38.0,
                    "theta_95_deg": 12.0,
                    "accel_barrel_erosion_mm_khr": 0.02,
                },
                constraints={"phi_saddle_v": -55.0, "direct_impingement_pct": 0.05},
                constraint_violation=0.0,
                feasible=True,
                wall_time_s=0.1,
                device=device,
                surrogate_episode=ep,
            )

    import gcp.worker as worker_mod

    monkeypatch.setattr(worker_mod, "get_problem", lambda _name: _FakeProb())

    work_dir = tmp_path / "work"
    gcs_dir = tmp_path / "gcs_mirror"
    run_shard(plan_path=plan_path, shard_index=0, num_shards=1, work_dir=work_dir, gcs_sync_dir=gcs_dir, device="cpu")
    assert len(eval_calls) == 4
    assert (gcs_dir / "status" / "shard_00.json").is_file()
    assert (gcs_dir / "previews" / "w00_d0000.json").is_file()

    # Re-running the same shard skips all 4 already-synced designs (preemption resume!)
    run_shard(plan_path=plan_path, shard_index=0, num_shards=1, work_dir=tmp_path / "work2", gcs_sync_dir=gcs_dir, device="cpu")
    assert len(eval_calls) == 4

    manifest_p = export_surrogate_dataset_manifest(gcs_dir)
    manifest_data = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert len(manifest_data["episodes"]) == 4

    # Also verify viewer snapshot + standalone HTML builder on the synced GCS mirror
    from scripts.build_viewer_snapshot import build_campaign_snapshot, embed_snapshot_html, load_design_preview

    snap = build_campaign_snapshot(gcs_dir)
    assert snap["counts"]["completed_ok"] == 4
    assert snap["counts"]["surrogate_episodes"] == 4
    assert len(snap["shards"]) == 1
    p0 = load_design_preview(gcs_dir, "w00_d0000")
    assert p0 is not None and "phi_v" in p0
    html_str = embed_snapshot_html(snap, previews={"w00_d0000": p0})
    assert "window.__MDO_STANDALONE_SNAPSHOT__" in html_str and len(html_str) > 10_000


def test_real_graphic_quick_git_optics_and_magnetic_nozzle(tmp_path: Path) -> None:
    """Real end-to-end GraPHIC PIC-MCC evaluations (no mocking!) -> canonical surrogate episodes."""
    import warp as wp

    dev = "cuda" if wp.is_cuda_available() else "cpu"
    ledger = CampaignLedger(tmp_path / "real_campaign")

    git_p = get_problem("git_optics")
    r_git = git_p.evaluate("real_git_0", git_p.nominal, fidelity="quick", device=dev, seed=1999)
    assert r_git.status == "ok", f"git_optics failed: {r_git.error}"
    assert r_git.surrogate_episode is not None
    assert r_git.surrogate_episode["grid_inputs"].shape[0] == 11
    assert r_git.surrogate_episode["target_fields"].shape[0] == 6
    assert r_git.objectives["exit_v_iz_kms"] > 10.0
    ledger.record(r_git)

    mn_p = get_problem("magnetic_nozzle")
    r_mn = mn_p.evaluate("real_mn_0", mn_p.nominal, fidelity="quick", device=dev, seed=2010)
    assert r_mn.status == "ok", f"magnetic_nozzle failed: {r_mn.error}"
    assert r_mn.surrogate_episode is not None
    assert r_mn.surrogate_episode["grid_inputs"].shape[0] == 11
    assert r_mn.surrogate_episode["target_fields"].shape[0] == 6
    assert r_mn.objectives["mach_exit"] > 0.5
    ledger.record(r_mn)

    manifest_p = export_surrogate_dataset_manifest(tmp_path / "real_campaign")
    m = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert len(m["episodes"]) == 2
