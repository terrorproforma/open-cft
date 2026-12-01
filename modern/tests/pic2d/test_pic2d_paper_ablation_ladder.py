"""Unit, CLI, merge, and literature schema tests for Item #3 (Performance Ablation Ladder)."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "modern" / "scripts" / "bench_paper_ablation_ladder.py"
LITERATURE_JSON_PATH = REPO_ROOT / "modern" / "scripts" / "paper_perf_literature.json"
LITERATURE_MD_PATH = REPO_ROOT / "modern" / "docs" / "paper_perf_literature_table.md"


def _load_bench_module():
    spec = importlib.util.spec_from_file_location("bench_paper_ablation_ladder", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


BENCH = _load_bench_module()


# ---------------------------------------------------------------------------
# 1. Metric formula verification
# ---------------------------------------------------------------------------


def test_compute_ablation_metrics_exact_formulas() -> None:
    m = BENCH.compute_ablation_metrics(
        warmup_steps=500,
        measured_steps=2000,
        elapsed_s=2.5,
        total_particles=1_440_000,
        dt_s=4.0e-12,
        l0_steps_per_sec=200.0,
        prev_steps_per_sec=640.0,
    )
    assert m["warmup_steps"] == 500
    assert m["measured_steps"] == 2000
    assert math.isclose(m["elapsed_s"], 2.5, rel_tol=1e-12)
    assert math.isclose(m["steps_per_sec"], 800.0, rel_tol=1e-12)
    assert math.isclose(m["ms_per_step"], 1.25, rel_tol=1e-12)
    assert m["total_particles"] == 1_440_000
    expected_psps = 1_440_000 * 800.0
    assert math.isclose(m["particles_steps_per_sec"], expected_psps, rel_tol=1e-12)
    expected_ns = 1.0e9 / expected_psps
    assert math.isclose(m["ns_per_particle_step"], expected_ns, rel_tol=1e-12)
    assert math.isclose(m["speedup_vs_L0"], 4.0, rel_tol=1e-12)
    assert math.isclose(m["delta_pct_vs_prev"], 25.0, rel_tol=1e-12)
    # 800 steps/s * 4e-12 s/step * 1e6 us/s * 3600 s/h = 11.52 us / wall-hour
    assert math.isclose(m["sim_us_per_wall_hour"], 11.52, rel_tol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"warmup_steps": -1, "measured_steps": 100, "elapsed_s": 1.0, "total_particles": 1000, "dt_s": 1e-12},
        {"warmup_steps": 0, "measured_steps": 0, "elapsed_s": 1.0, "total_particles": 1000, "dt_s": 1e-12},
        {"warmup_steps": 0, "measured_steps": 100, "elapsed_s": 0.0, "total_particles": 1000, "dt_s": 1e-12},
        {"warmup_steps": 0, "measured_steps": 100, "elapsed_s": float("nan"), "total_particles": 1000, "dt_s": 1e-12},
        {"warmup_steps": 0, "measured_steps": 100, "elapsed_s": 1.0, "total_particles": 0, "dt_s": 1e-12},
        {"warmup_steps": 0, "measured_steps": 100, "elapsed_s": 1.0, "total_particles": 1000, "dt_s": -1e-12},
    ],
)
def test_compute_ablation_metrics_rejects_invalid_inputs(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        BENCH.compute_ablation_metrics(**kwargs)


# ---------------------------------------------------------------------------
# 2. Rung ordering, aliases, and cumulative config validation
# ---------------------------------------------------------------------------


def test_resolve_rungs_ordering_aliases_and_optional_t12() -> None:
    default_rungs = BENCH.resolve_rungs("default", include_t12_super_kernel=False)
    assert [r.rung_id for r in default_rungs] == [
        "L0_explicit_cic",
        "L1_ecsim_pregraph",
        "L2_ecsim_stepgraph",
        "L3_plus_t11_hybrid_mg",
        "L4_plus_t13_async_sync",
        "L5_plus_w7_radix_coulomb",
        "L6_plus_t21_cutcell",
        "L7_plus_t23_darwin",
    ]

    with_t12 = BENCH.resolve_rungs("default", include_t12_super_kernel=True)
    assert len(with_t12) == 9
    assert with_t12[-1].rung_id == "L8_t12_super_kernel"
    assert with_t12[-1].comparable_to_full_physics is False

    # Out-of-order short aliases are deduplicated and sorted into canonical ladder order
    subset = BENCH.resolve_rungs("L5,L0,L3_plus_t11_hybrid_mg,L0")
    assert [r.rung_id for r in subset] == [
        "L0_explicit_cic",
        "L3_plus_t11_hybrid_mg",
        "L5_plus_w7_radix_coulomb",
    ]

    with pytest.raises(ValueError, match="Unknown rung"):
        BENCH.resolve_rungs("L0,L99_invalid")


def test_every_rung_builds_valid_stable_config() -> None:
    from cft_revival.pic2d.models import Grid2D, require_stable, stability_report

    geom = BENCH.build_brandt_geometry("brandt2016-divergent")
    grid = Grid2D(geom, radial_cells=51, axial_cells=205)
    field, field_src = BENCH.load_brandt_field(grid, field_mode="analytic")
    assert field_src == "analytic_3cusp_brandt"
    macro_w = BENCH.compute_macro_weight_for_target_particles(geom, target_particles=1_440_000)

    all_rungs = BENCH.resolve_rungs("all")
    configs: dict[str, tuple[Any, Any, dict[str, Any]]] = {}
    for spec in all_rungs:
        cfg, xs, sim_kwargs = BENCH.build_rung_config(spec, grid=grid, dt_ps=4.0, macro_weight=macro_w)
        configs[spec.rung_id] = (cfg, xs, sim_kwargs)
        relax = bool(cfg.field_scheme is not None and cfg.field_scheme.relax_explicit_stability_gates)
        report = stability_report(
            cfg.grid,
            cfg.dt_s,
            reference_density_per_m3=cfg.reference_density_per_m3,
            reference_electron_temperature_ev=cfg.reference_electron_temperature_ev,
            max_b_t=field.max_b_t,
            max_electron_energy_ev=cfg.max_electron_energy_ev,
            max_collision_probability=0.0,
            limits=cfg.limits,
            relax_omega_pe=relax and cfg.ecsim_active,
            relax_debye=relax and (cfg.ec_gather_active or cfg.shape_order == 2),
            relax_omega_ce=relax and cfg.magnetized_pusher_active,
        )
        require_stable(report)

    # Verify exact feature progression across L0..L8
    c0, _, k0 = configs["L0_explicit_cic"]
    assert not c0.exact_ecsim_active and c0.shape_order == 1 and k0["step_graph"] is False
    assert not c0.async_sync_active and c0.sync_steps == 50
    assert c0.coulomb is not None and c0.coulomb.ordering_mode == "radix"

    c1, _, k1 = configs["L1_ecsim_pregraph"]
    assert c1.exact_ecsim_active and c1.shape_order == 2 and k1["step_graph"] is False

    c2, _, k2 = configs["L2_ecsim_stepgraph"]
    assert c2.exact_ecsim_active and k2["step_graph"] is True

    c4, _, _ = configs["L4_plus_t13_async_sync"]
    assert c4.async_sync_active and c4.sync_steps == 250
    assert c4.coulomb is not None and c4.coulomb.ordering_mode == "radix"

    c5, _, _ = configs["L5_plus_w7_radix_coulomb"]
    assert c5.coulomb is not None and c5.coulomb.ordering_mode == "radix-hash"
    assert not c5.cut_cell_active

    c6, _, _ = configs["L6_plus_t21_cutcell"]
    assert c6.cut_cell_active and not c6.darwin_em_active

    c7, _, _ = configs["L7_plus_t23_darwin"]
    assert c7.cut_cell_active and c7.darwin_em_active

    c8, xs8, _ = configs["L8_t12_super_kernel"]
    assert c8.super_particle_active and c8.shape_order == 1
    assert c8.coulomb is None and c8.xe2 is None and xs8.is_legacy_set


# ---------------------------------------------------------------------------
# 3. CLI --dry-run, --quick, and hardware metadata detection
# ---------------------------------------------------------------------------


def test_cli_dry_run_and_quick_outputs(tmp_path: Path) -> None:
    out_json = tmp_path / "dry_run.json"
    out_md = tmp_path / "dry_run.md"
    rc = BENCH.main(
        [
            "--dry-run",
            "--preset",
            "brandt_1.4m",
            "--quick",
            "--include-t12-super-kernel",
            "--field-mode",
            "analytic",
            "--device",
            "cpu",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
        ]
    )
    assert rc == 0
    assert out_json.exists()
    assert out_md.exists()

    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["schema"] == BENCH.SCHEMA_VERSION
    hw = doc["hardware"]
    for key in ("gpu_name", "compute_capability", "vram_gb", "cuda_version", "warp_version", "git_sha", "hostname"):
        assert key in hw

    wl = doc["workload"]
    assert wl["preset"] == "brandt_1.4m"
    assert wl["nr"] == 51 and wl["nz"] == 205
    assert wl["target_particles"] == 1_440_000
    assert wl["warmup_steps"] == 250
    assert wl["measured_steps"] == 500
    assert wl["dry_run"] is True

    assert len(doc["rungs"]) == 9
    assert all(r["status"] == "dry_run_validated" for r in doc["rungs"])

    md = out_md.read_text(encoding="utf-8")
    assert "L0_explicit_cic" in md
    assert "L7_plus_t23_darwin" in md
    assert "L8_t12_super_kernel" in md


# ---------------------------------------------------------------------------
# 4. Multi-GPU --merge-json -> combined JSON, Markdown & LaTeX table
# ---------------------------------------------------------------------------


def _make_mock_gpu_payload(
    gpu_name: str,
    sm: str,
    vram_gb: float,
    host: str,
    base_l0_sps: float,
    *,
    nr: int = 51,
    nz: int = 205,
) -> dict[str, Any]:
    multipliers = {
        "L0_explicit_cic": 1.00,
        "L1_ecsim_pregraph": 0.45,
        "L2_ecsim_stepgraph": 1.35,
        "L3_plus_t11_hybrid_mg": 1.95,
        "L4_plus_t13_async_sync": 2.45,
        "L5_plus_w7_radix_coulomb": 3.10,
        "L6_plus_t21_cutcell": 3.09,
        "L7_plus_t23_darwin": 3.08,
    }
    rungs_out = []
    prev_sps = None
    for spec in BENCH.resolve_rungs("default"):
        sps = base_l0_sps * multipliers[spec.rung_id]
        measured = 2000
        elapsed = measured / sps
        m = BENCH.compute_ablation_metrics(
            warmup_steps=500,
            measured_steps=measured,
            elapsed_s=elapsed,
            total_particles=1_440_000,
            dt_s=4.0e-12,
            l0_steps_per_sec=base_l0_sps,
            prev_steps_per_sec=prev_sps,
        )
        prev_sps = sps
        rungs_out.append(
            {
                "rung_id": spec.rung_id,
                "short_id": spec.short_id,
                "label": spec.label,
                "description": spec.description,
                "comparable_to_full_physics": True,
                "status": "completed",
                "flags": {},
                "metrics": m,
            }
        )
    return {
        "schema": BENCH.SCHEMA_VERSION,
        "hardware": {
            "gpu_name": gpu_name,
            "compute_capability": sm,
            "vram_gb": vram_gb,
            "cuda_version": "12.8",
            "warp_version": "1.14.0",
            "git_sha": "abcdef123456",
            "hostname": host,
        },
        "workload": {
            "preset": "brandt_1.4m",
            "design": "brandt2016-divergent",
            "nr": nr,
            "nz": nz,
            "target_particles": 1_440_000,
            "dt_ps": 4.0,
            "warmup_steps": 500,
            "measured_steps": 2000,
        },
        "rungs": rungs_out,
    }


def test_merge_json_produces_combined_markdown_and_latex(tmp_path: Path) -> None:
    p_5090 = tmp_path / "rtx5090.json"
    p_a100 = tmp_path / "a100.json"
    p_h100 = tmp_path / "h100.json"
    p_5090.write_text(
        json.dumps(_make_mock_gpu_payload("NVIDIA GeForce RTX 5090", "12.0", 32.0, "workstation", 320.0)),
        encoding="utf-8",
    )
    p_a100.write_text(
        json.dumps(_make_mock_gpu_payload("NVIDIA A100-SXM4-40GB", "8.0", 40.0, "gcp-a100", 210.0)),
        encoding="utf-8",
    )
    p_h100.write_text(
        json.dumps(_make_mock_gpu_payload("NVIDIA H100 80GB HBM3", "9.0", 80.0, "gcp-h100", 390.0)),
        encoding="utf-8",
    )

    merged_json = tmp_path / "merged.json"
    merged_md = tmp_path / "merged.md"
    merged_tex = tmp_path / "merged.tex"

    rc = BENCH.main(
        [
            "--merge-json",
            f"{p_5090},{p_a100},{p_h100}",
            "--output-json",
            str(merged_json),
            "--output-md",
            str(merged_md),
            "--output-tex",
            str(merged_tex),
        ]
    )
    assert rc == 0

    merged = json.loads(merged_json.read_text(encoding="utf-8"))
    assert merged["schema"] == BENCH.MERGE_SCHEMA_VERSION
    assert merged["warnings"] == []
    assert [g["column_label"] for g in merged["gpus"]] == ["RTX 5090", "A100 40GB", "H100 80GB HBM3"]
    assert len(merged["rungs"]) == 8
    assert merged["literature_count"] >= 8

    # Verify exact merged metric values for L5 across all 3 GPUs
    l5 = next(r for r in merged["rungs"] if r["rung_id"] == "L5_plus_w7_radix_coulomb")
    assert math.isclose(l5["per_gpu"]["RTX 5090"]["speedup_vs_L0"], 3.10, rel_tol=1e-9)
    assert math.isclose(l5["per_gpu"]["A100 40GB"]["steps_per_sec"], 210.0 * 3.10, rel_tol=1e-9)
    assert math.isclose(l5["per_gpu"]["H100 80GB HBM3"]["steps_per_sec"], 390.0 * 3.10, rel_tol=1e-9)

    md_text = merged_md.read_text(encoding="utf-8")
    for token in ("RTX 5090", "A100 40GB", "H100 80GB HBM3", "L0_explicit_cic", "L7_plus_t23_darwin", "```latex"):
        assert token in md_text

    tex_text = merged_tex.read_text(encoding="utf-8")
    for token in (
        "\\begin{table*}",
        "\\toprule",
        "\\cmidrule",
        "\\midrule",
        "\\bottomrule",
        "RTX 5090",
        "A100 40GB",
        "H100 80GB HBM3",
        "3.10$\\times$",
    ):
        assert token in tex_text


def test_merge_json_warns_on_workload_mismatch_and_rejects_bad_schema() -> None:
    p1 = _make_mock_gpu_payload("NVIDIA GeForce RTX 5090", "12.0", 32.0, "host1", 300.0, nr=51, nz=205)
    p2 = _make_mock_gpu_payload("NVIDIA H100 80GB HBM3", "9.0", 80.0, "host2", 400.0, nr=26, nz=104)
    merged = BENCH.merge_ablation_payloads([p1, p2])
    assert any("nr=" in w for w in merged["warnings"])
    assert any("nz=" in w for w in merged["warnings"])

    bad = dict(p1)
    bad["schema"] = "wrong.schema.v0"
    with pytest.raises(ValueError, match="unsupported schema"):
        BENCH.merge_ablation_payloads([bad])


# ---------------------------------------------------------------------------
# 5. Schema & citation integrity of paper_perf_literature.json & table .md
# ---------------------------------------------------------------------------


def test_paper_perf_literature_json_schema_and_consistency() -> None:
    assert LITERATURE_JSON_PATH.exists(), f"Missing {LITERATURE_JSON_PATH}"
    doc = json.loads(LITERATURE_JSON_PATH.read_text(encoding="utf-8"))
    assert doc["schema"] == "open-cft.paper-perf-literature.v1"
    assert isinstance(doc.get("description"), str) and doc["description"].strip()
    assert "ns_per_particle_step" in doc.get("metric_definitions", {})

    entries = doc.get("entries")
    assert isinstance(entries, list) and len(entries) >= 8

    required_str_fields = (
        "id",
        "code",
        "category",
        "citation",
        "authors",
        "title",
        "venue",
        "dimensionality",
        "formulation",
        "collisions",
        "precision",
        "hardware",
        "reported_metric",
        "caveats",
    )
    allowed_categories = {"explicit_em_gpu", "implicit_ecsim", "hall_cft_2d_pic_mcc"}
    seen_ids: set[str] = set()
    codes_blob = []

    for entry in entries:
        for field in required_str_fields:
            assert isinstance(entry.get(field), str) and entry[field].strip(), f"Empty {field} in {entry.get('id')}"
        assert entry["id"] not in seen_ids, f"Duplicate entry id {entry['id']}"
        seen_ids.add(entry["id"])
        assert entry["category"] in allowed_categories
        assert isinstance(entry.get("year"), int) and 2005 <= entry["year"] <= 2030

        # Every entry must have a verifiable primary identifier (DOI or arXiv ID)
        doi = entry.get("doi")
        arxiv = entry.get("arxiv")
        assert (isinstance(doi, str) and doi.startswith("10.")) or (isinstance(arxiv, str) and len(arxiv) >= 9), (
            f"Entry {entry['id']} lacks a valid DOI or arXiv identifier"
        )

        # If both ns_per_particle_step and particle_steps_per_sec_per_gpu are reported, verify exact inverse identity
        ns = entry.get("ns_per_particle_step")
        psps = entry.get("particle_steps_per_sec_per_gpu")
        if ns is not None:
            assert isinstance(ns, (int, float)) and ns > 0.0
        if psps is not None:
            assert isinstance(psps, (int, float)) and psps > 0.0
        if ns is not None and psps is not None:
            assert math.isclose(ns * psps, 1.0e9, rel_tol=1e-6), (
                f"Inconsistent ns*psps in {entry['id']}: {ns} * {psps} != 1e9"
            )

        codes_blob.append(f"{entry['code']} {entry['citation']}".lower())

    joined = " | ".join(codes_blob)
    for required_family in ("warpx", "picongpu", "edipic-2d", "ecsim", "brandt"):
        assert required_family in joined, f"Missing required literature family: {required_family}"


def test_paper_perf_literature_markdown_table_exists_and_complete() -> None:
    assert LITERATURE_MD_PATH.exists(), f"Missing {LITERATURE_MD_PATH}"
    text = LITERATURE_MD_PATH.read_text(encoding="utf-8")
    for token in (
        "WarpX",
        "PIConGPU",
        "EDIPIC-2D",
        "ECsim",
        "Brandt",
        "Marks & Gorodetsky",
        "\\begin{table*}",
        "\\bottomrule",
    ):
        assert token in text, f"Expected {token!r} in {LITERATURE_MD_PATH}"
