#!/usr/bin/env python3
"""Summarize a GraPHIC MDO campaign: feasibility, Pareto front, hypervolume & surrogate bundle.

Examples:
  # Print Markdown Pareto summary to stdout
  python MDO/scripts/summarize_campaign.py --campaign-dir MDO/campaigns/git_tier0_v1

  # Save both Markdown report and machine-readable JSON summary
  python MDO/scripts/summarize_campaign.py \\
      --campaign-dir MDO/campaigns/git_tier0_v1 \\
      --output-md MDO/campaigns/git_tier0_v1/summary.md \\
      --output-json MDO/campaigns/git_tier0_v1/summary.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

MDO_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = MDO_ROOT.parent
for _p in (MDO_ROOT, REPO_ROOT / "modern" / "src", REPO_ROOT / "modern"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core.ledger import CampaignLedger  # noqa: E402
from core.pareto import crowding_distance, hypervolume_mc, pareto_front_indices  # noqa: E402
from core.space import DesignSpace  # noqa: E402
from problems.registry import available_problems, get_problem  # noqa: E402

_WAVE_RE = re.compile(r"^w(\d+)_")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _infer_wave(design_id: str, design_meta: dict[str, dict[str, Any]]) -> int:
    if design_id in design_meta and "wave" in design_meta[design_id]:
        return int(design_meta[design_id]["wave"])
    m = _WAVE_RE.match(design_id)
    return int(m.group(1)) if m else 0


def _fmt_val(val: Any) -> str:
    if val is None or val == "":
        return "-"
    if isinstance(val, bool):
        return "yes" if val else "no"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        v = float(val)
        av = abs(v)
        if av == 0.0:
            return "0"
        if av >= 1.0e5 or av < 1.0e-3:
            return f"{v:.3e}"
        if av >= 100.0:
            return f"{v:.1f}"
        if av >= 10.0:
            return f"{v:.2f}"
        return f"{v:.3f}"
    return str(val)


def analyze_campaign(
    campaign_dir: Path,
    *,
    problem_override: str | None = None,
    hv_samples: int = 20000,
    seed: int = 42,
) -> tuple[dict[str, Any], DesignSpace]:
    """Compute campaign statistics, constrained Pareto front, and hypervolume."""
    ledger = CampaignLedger(campaign_dir)
    rows = ledger.load_all()

    plan_path = campaign_dir / "plan.json"
    plan: dict[str, Any] = {}
    if plan_path.is_file():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))

    problem_name = (
        problem_override
        or plan.get("problem")
        or next((r.get("problem") for r in rows if r.get("problem")), None)
    )
    if not problem_name:
        raise ValueError(
            f"Cannot determine problem name from {campaign_dir}; pass --problem explicitly."
        )

    problem = get_problem(str(problem_name))
    space = problem.space

    design_meta: dict[str, dict[str, Any]] = {
        str(d["design_id"]): d for d in plan.get("designs", []) if "design_id" in d
    }

    planned_count = len(plan.get("designs", []))
    completed_count = len(rows)
    ok_rows = [r for r in rows if r.get("status") == "ok" and r.get("objectives")]
    err_rows = [r for r in rows if r.get("status") != "ok"]
    feas_rows = [r for r in ok_rows if bool(r.get("feasible", False))]
    infeas_rows = [r for r in ok_rows if not bool(r.get("feasible", False))]

    # Count verified surrogate .npz episodes
    episode_count = sum(
        1
        for r in ok_rows
        if r.get("episode_file") and (ledger.episodes_dir / str(r["episode_file"])).is_file()
    )
    if episode_count == 0 and ledger.episodes_dir.is_dir():
        episode_count = len(list(ledger.episodes_dir.glob("episode_*.npz")))

    wall_times = [float(r["wall_time_s"]) for r in rows if r.get("wall_time_s") is not None]
    mean_wall_s = float(np.mean(wall_times)) if wall_times else 0.0
    median_wall_s = float(np.median(wall_times)) if wall_times else 0.0
    total_wall_s = float(np.sum(wall_times)) if wall_times else 0.0

    # Wave breakdown
    waves_map: dict[int, dict[str, int]] = {}
    for r in rows:
        w = _infer_wave(str(r["design_id"]), design_meta)
        slot = waves_map.setdefault(w, {"completed": 0, "ok": 0, "feasible": 0, "errors": 0})
        slot["completed"] += 1
        if r.get("status") == "ok":
            slot["ok"] += 1
            if r.get("feasible"):
                slot["feasible"] += 1
        else:
            slot["errors"] += 1

    # Pareto front + hypervolume
    pareto_records: list[dict[str, Any]] = []
    hv_value = 0.0
    best_per_obj: dict[str, dict[str, Any]] = {}

    if ok_rows:
        objs_min = np.asarray(
            [space.objectives_to_minimization(r["objectives"]) for r in ok_rows],
            dtype=np.float64,
        )
        cvs = np.asarray(
            [
                float(
                    r.get(
                        "constraint_violation",
                        space.total_constraint_violation(r.get("constraints", {})),
                    )
                )
                for r in ok_rows
            ],
            dtype=np.float64,
        )
        ref_dict = {o.name: float(o.ref_worst) for o in space.objectives}
        ref_min = space.objectives_to_minimization(ref_dict)

        front_idx = pareto_front_indices(objs_min, cvs)
        crowd = crowding_distance(objs_min, front_idx) if front_idx else np.zeros(0)

        hv_value = hypervolume_mc(
            objs_min,
            ref_min,
            constraint_violations=cvs,
            n_samples=hv_samples,
            seed=seed,
        )

        # Sort Pareto front by first objective (best first in minimization convention)
        order = sorted(range(len(front_idx)), key=lambda i: float(objs_min[front_idx[i], 0]))
        for local_i in order:
            r_idx = front_idx[local_i]
            rec = ok_rows[r_idx]
            did = str(rec["design_id"])
            meta = design_meta.get(did, {})
            cd_val = float(crowd[local_i])
            pareto_records.append(
                {
                    "design_id": did,
                    "wave": _infer_wave(did, design_meta),
                    "source": str(meta.get("source", "-")),
                    "feasible": bool(rec.get("feasible", False)),
                    "constraint_violation": float(cvs[r_idx]),
                    "crowding_distance": None if not np.isfinite(cd_val) else round(cd_val, 4),
                    "wall_time_s": float(rec.get("wall_time_s", 0.0)),
                    "objectives": dict(rec.get("objectives", {})),
                    "constraints": dict(rec.get("constraints", {})),
                    "params": dict(rec.get("params", {})),
                    "episode_file": rec.get("episode_file"),
                }
            )

        # Best single value for each objective (prefer feasible pool if non-empty)
        pool = feas_rows if feas_rows else ok_rows
        for spec in space.objectives:
            key_fn = (
                (lambda r, k=spec.name: float(r["objectives"][k]))
            )
            best_r = max(pool, key=key_fn) if spec.sense == "maximize" else min(pool, key=key_fn)
            best_per_obj[spec.name] = {
                "design_id": str(best_r["design_id"]),
                "value": float(best_r["objectives"][spec.name]),
                "sense": spec.sense,
                "units": spec.units,
                "feasible": bool(best_r.get("feasible", False)),
            }

    summary = {
        "schema_version": 1,
        "generated_at_utc": _utc_now_iso(),
        "campaign_dir": str(campaign_dir.resolve()),
        "campaign_id": str(plan.get("campaign_id") or campaign_dir.name),
        "problem": str(problem_name),
        "thruster": str(space.metadata.get("thruster", problem_name)),
        "fidelity": str(plan.get("fidelity") or (rows[0].get("fidelity") if rows else "unknown")),
        "counts": {
            "planned": planned_count,
            "completed": completed_count,
            "ok": len(ok_rows),
            "feasible": len(feas_rows),
            "infeasible": len(infeas_rows),
            "errors": len(err_rows),
            "pareto_rank0": len(pareto_records),
            "pareto_rank0_feasible": sum(1 for p in pareto_records if p["feasible"]),
            "surrogate_episodes": episode_count,
        },
        "timing": {
            "mean_wall_time_s": round(mean_wall_s, 3),
            "median_wall_time_s": round(median_wall_s, 3),
            "total_wall_time_s": round(total_wall_s, 3),
        },
        "hypervolume_mc": float(hv_value),
        "hypervolume_ref_worst": {o.name: float(o.ref_worst) for o in space.objectives},
        "waves": {str(k): waves_map[k] for k in sorted(waves_map.keys())},
        "best_per_objective": best_per_obj,
        "pareto_front": pareto_records,
    }
    return summary, space


def format_summary_markdown(
    summary: dict[str, Any],
    space: DesignSpace,
    *,
    top_k: int | None = None,
) -> str:
    """Format the campaign summary and Pareto-optimal designs as clean GitHub-Flavored Markdown."""
    c = summary["counts"]
    t = summary["timing"]
    lines: list[str] = []

    lines.append(f"# MDO Campaign Summary: `{summary['campaign_id']}`")
    lines.append("")
    lines.append(
        f"- **Problem:** `{summary['problem']}` ({summary['thruster']}) | "
        f"**Fidelity:** `{summary['fidelity']}`"
    )
    lines.append(f"- **Campaign Directory:** `{summary['campaign_dir']}`")
    lines.append(f"- **Generated (UTC):** {summary['generated_at_utc']}")
    lines.append("")

    lines.append("## Campaign Overview")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| :--- | ---: |")
    if c["planned"] > 0:
        lines.append(f"| Planned Designs | {c['planned']} |")
    lines.append(f"| Completed Designs | {c['completed']} |")
    lines.append(f"| Succeeded (`status=ok`) | {c['ok']} |")
    lines.append(f"| Feasible Designs | {c['feasible']} |")
    lines.append(f"| Infeasible Designs | {c['infeasible']} |")
    lines.append(f"| Errors | {c['errors']} |")
    lines.append(f"| Rank-0 Pareto Front Size | {c['pareto_rank0']} ({c['pareto_rank0_feasible']} feasible) |")
    lines.append(f"| Dominated Hypervolume (`hypervolume_mc`) | {_fmt_val(summary['hypervolume_mc'])} |")
    lines.append(f"| Mean Wall Time / Design | {t['mean_wall_time_s']:.2f} s |")
    lines.append(f"| Total GPU/CPU Compute Time | {t['total_wall_time_s']:.1f} s |")
    lines.append(f"| Surrogate `.npz` Episodes | {c['surrogate_episodes']} |")
    lines.append("")

    if summary["waves"]:
        lines.append("## Wave Breakdown")
        lines.append("")
        lines.append("| Wave | Completed | OK | Feasible | Errors |")
        lines.append("| ---: | ---: | ---: | ---: | ---: |")
        for w_key, w_stats in summary["waves"].items():
            lines.append(
                f"| {w_key} | {w_stats['completed']} | {w_stats['ok']} | "
                f"{w_stats['feasible']} | {w_stats['errors']} |"
            )
        lines.append("")

    if summary["best_per_objective"]:
        lines.append("## Best Individual Objectives")
        lines.append("")
        lines.append("| Objective | Sense | Best Value | Design ID | Feasible |")
        lines.append("| :--- | :--- | ---: | :--- | :--- |")
        for o in space.objectives:
            info = summary["best_per_objective"].get(o.name)
            if not info:
                continue
            unit_str = f" {o.units}" if o.units else ""
            lines.append(
                f"| `{o.name}` | {o.sense} | {_fmt_val(info['value'])}{unit_str} | "
                f"`{info['design_id']}` | {_fmt_val(info['feasible'])} |"
            )
        lines.append("")

    pareto_rows = summary["pareto_front"]
    if top_k is not None and top_k > 0:
        pareto_rows = pareto_rows[:top_k]

    lines.append("## Rank-0 Pareto-Optimal Thruster Designs")
    lines.append("")
    if not pareto_rows:
        lines.append("_No completed designs available yet._")
        lines.append("")
        return "\n".join(lines)

    obj_headers = [
        f"{o.name} ({'↑' if o.sense == 'maximize' else '↓'}" + (f" {o.units})" if o.units else ")")
        for o in space.objectives
    ]
    con_headers = [f"{cn.name}" + (f" ({cn.units})" if cn.units else "") for cn in space.constraints]
    var_headers = [v.name for v in space.variables]

    headers = ["Design ID", "Wave", "Source", "Feas."] + obj_headers + con_headers + var_headers
    aligns = [":---", "---:", ":---", ":---"] + ["---:"] * (len(obj_headers) + len(con_headers) + len(var_headers))

    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(aligns) + " |")

    for p in pareto_rows:
        row_cells = [
            f"`{p['design_id']}`",
            str(p["wave"]),
            str(p["source"]),
            "yes" if p["feasible"] else f"no (cv={_fmt_val(p['constraint_violation'])})",
        ]
        for o in space.objectives:
            row_cells.append(_fmt_val(p["objectives"].get(o.name)))
        for cn in space.constraints:
            row_cells.append(_fmt_val(p["constraints"].get(cn.name)))
        for v in space.variables:
            row_cells.append(_fmt_val(p["params"].get(v.name)))
        lines.append("| " + " | ".join(row_cells) + " |")

    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize completed GraPHIC MDO campaign results, Pareto front, and hypervolume."
    )
    parser.add_argument(
        "--campaign-dir",
        type=str,
        required=True,
        help="Path to the MDO campaign directory containing results/ and episodes/.",
    )
    parser.add_argument(
        "--problem",
        choices=available_problems(),
        default=None,
        help="Optional problem name override (inferred automatically from plan.json or results/).",
    )
    parser.add_argument("--output-md", type=str, default=None, help="Optional path to write Markdown summary.")
    parser.add_argument("--output-json", type=str, default=None, help="Optional path to write JSON summary.")
    parser.add_argument(
        "--hv-samples",
        type=int,
        default=20000,
        help="Monte Carlo sample count for dominated hypervolume estimation (default: 20000).",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for hypervolume MC estimate (default: 42).")
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Optional cap on rows printed in the Pareto table.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    campaign_dir = Path(args.campaign_dir)
    if not campaign_dir.exists():
        raise SystemExit(f"error: campaign directory not found: {campaign_dir}")

    summary, space = analyze_campaign(
        campaign_dir,
        problem_override=args.problem,
        hv_samples=args.hv_samples,
        seed=args.seed,
    )
    md = format_summary_markdown(summary, space, top_k=args.top_k)

    print(md)

    if args.output_md:
        md_path = Path(args.output_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md, encoding="utf-8")

    if args.output_json:
        json_path = Path(args.output_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
