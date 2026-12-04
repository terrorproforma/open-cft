"""Preemption-safe MDO campaign ledger and canonical surrogate-models/ dataset exporter."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .evaluator import EvaluationResult

SURROGATE_INPUT_CHANNELS: tuple[str, ...] = (
    "r_norm",
    "z_norm",
    "dr_norm",
    "dz_norm",
    "sdf",
    "plasma_mask",
    "eps_r",
    "br_t",
    "bz_t",
    "b_mag_t",
    "psi_norm",
)

SURROGATE_TARGET_CHANNELS: tuple[str, ...] = (
    "phi_v",
    "log10_ne",
    "log10_ni",
    "te_ev",
    "v_ir_kms",
    "v_iz_kms",
)


class CampaignLedger:
    """Stores per-design JSON records and canonical surrogate ``.npz`` episodes.

    Uses one file per design (``results/<design_id>.json`` + ``episodes/episode_<design_id>.npz``)
    so parallel GCP Spot GPU shards NEVER contend on a shared file and preemption loses
    zero previously completed designs.
    """

    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir)
        self.results_dir = self.root / "results"
        self.episodes_dir = self.root / "episodes"
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.episodes_dir.mkdir(parents=True, exist_ok=True)

    def completed_ids(self) -> set[str]:
        return {p.stem for p in self.results_dir.glob("*.json")}

    def record(self, res: EvaluationResult) -> Path:
        ep_rel: str | None = None
        if res.surrogate_episode is not None and res.status == "ok":
            ep_name = f"episode_{res.design_id}.npz"
            ep_path = self.episodes_dir / ep_name
            tmp_ep = ep_path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp_ep, **res.surrogate_episode)
            tmp_ep.replace(ep_path)
            ep_rel = ep_name

        rec = res.to_ledger_record(episode_file=ep_rel)
        out_p = self.results_dir / f"{res.design_id}.json"
        tmp_p = out_p.with_suffix(".tmp.json")
        tmp_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        tmp_p.replace(out_p)
        return out_p

    def load_all(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for p in sorted(self.results_dir.glob("*.json")):
            rows.append(json.loads(p.read_text(encoding="utf-8")))
        return rows

    def write_summary_csv(self, csv_path: str | Path | None = None) -> Path:
        rows = self.load_all()
        target = Path(csv_path) if csv_path else (self.root / "ledger.csv")
        if not rows:
            target.write_text("", encoding="utf-8")
            return target
        param_keys = sorted({k for r in rows for k in r.get("params", {}).keys()})
        obj_keys = sorted({k for r in rows for k in r.get("objectives", {}).keys()})
        con_keys = sorted({k for r in rows for k in r.get("constraints", {}).keys()})
        fieldnames = (
            ["design_id", "problem", "fidelity", "status", "feasible", "constraint_violation", "wall_time_s", "device", "episode_file"]
            + [f"param.{k}" for k in param_keys]
            + [f"obj.{k}" for k in obj_keys]
            + [f"con.{k}" for k in con_keys]
        )
        with target.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                flat = {
                    "design_id": r["design_id"],
                    "problem": r["problem"],
                    "fidelity": r["fidelity"],
                    "status": r["status"],
                    "feasible": r["feasible"],
                    "constraint_violation": r["constraint_violation"],
                    "wall_time_s": r["wall_time_s"],
                    "device": r["device"],
                    "episode_file": r.get("episode_file") or "",
                }
                for k in param_keys:
                    flat[f"param.{k}"] = r.get("params", {}).get(k, "")
                for k in obj_keys:
                    flat[f"obj.{k}"] = r.get("objectives", {}).get(k, "")
                for k in con_keys:
                    flat[f"con.{k}"] = r.get("constraints", {}).get(k, "")
                writer.writerow(flat)
        return target


def export_surrogate_dataset_manifest(
    campaign_dir: str | Path,
    *,
    fidelity_id: str = "tier0_2d",
    feasible_only: bool = False,
) -> Path:
    """Write ``episodes/manifest.json`` so ``surrogate-models/`` can load the MDO campaign directly."""
    ledger = CampaignLedger(campaign_dir)
    rows = ledger.load_all()
    episodes_meta: list[dict[str, Any]] = []
    param_names: list[str] = []
    obj_names: list[str] = []

    for r in rows:
        if r.get("status") != "ok":
            continue
        if feasible_only and not r.get("feasible", False):
            continue
        ep_file = r.get("episode_file")
        if not ep_file or not (ledger.episodes_dir / ep_file).is_file():
            continue
        if not param_names:
            param_names = list(r.get("params", {}).keys())
        if not obj_names:
            obj_names = list(r.get("objectives", {}).keys())
        z = np.load(ledger.episodes_dir / ep_file)
        episodes_meta.append(
            {
                "id": r["design_id"],
                "file": ep_file,
                "fidelity_id": r.get("fidelity", fidelity_id),
                "feasible": bool(r.get("feasible", False)),
                "shape": list(z["grid_inputs"].shape),
            }
        )

    manifest = {
        "schema_version": 1,
        "source": f"mdo_campaign:{Path(campaign_dir).name}",
        "fidelity_id": fidelity_id,
        "input_channels": list(SURROGATE_INPUT_CHANNELS),
        "target_channels": list(SURROGATE_TARGET_CHANNELS),
        "global_params": param_names,
        "objectives": obj_names,
        "episodes": episodes_meta,
    }
    manifest_path = ledger.episodes_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path
