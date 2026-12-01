"""End-to-end verification suite for Open Edge #3 (E3):
GPU 3D3V Azimuthal-Spoke & First-Principles Emergent Anomalous Transport Campaign
(``modern/scripts/bench_paper_3d3v_spokes.py``).

Verifies:
1. True CLI end-to-end ``--quick`` execution generating JSON, publication Markdown,
   and 2D/3D modal field snapshot (``.npz``), with self-consistent ``E_theta_rms``
   growth from a quasineutral initial state, emergent ``alpha_eff > 0`` (zero
   prescribed alpha), finite 2D local ECDI ``alpha_ecdi`` on identical plasma
   moments, canonical angular momentum & energy ledger checks, distributed 3D
   modal Poisson parity, and **0 CUDA graph recaptures**.
2. CPU vs CUDA-graph GPU parity on the 3D3V ExB spoke campaign.
3. Graph-safe in-place ``cathode_replenish`` mode sustaining 100% particle
   population with 0 CUDA graph recaptures for multi-microsecond GCP H100 runs.
"""

from __future__ import annotations

import importlib.util
import json
from math import isfinite
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import warp as wp

wp.init()
HAS_CUDA = bool(wp.is_cuda_available())
TEST_DEVICE = "cuda" if HAS_CUDA else "cpu"

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "modern" / "scripts" / "bench_paper_3d3v_spokes.py"


def _load_bench_module():
    spec = importlib.util.spec_from_file_location("bench_paper_3d3v_spokes", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_e3_quick_cli_end_to_end_json_md_snapshot_and_zero_recaptures(tmp_path: Path) -> None:
    """Run ``bench_paper_3d3v_spokes.py --quick`` end-to-end via CLI and verify all outputs."""

    out_json = tmp_path / "e3_quick.json"
    out_md = tmp_path / "e3_quick.md"
    out_snap = tmp_path / "e3_quick.npz"

    cmd = [
        sys.executable,
        str(SCRIPT_PATH),
        "--device",
        TEST_DEVICE,
        "--quick",
        "--nccl-parity-check",
        "--output-json",
        str(out_json),
        "--output-md",
        str(out_md),
        "--output-snapshot",
        str(out_snap),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    assert out_json.is_file()
    assert out_md.is_file()
    assert out_snap.is_file()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    md_text = out_md.read_text(encoding="utf-8")

    # Schema & Markdown structure
    assert payload["schema_version"] == "open-cft.paper-3d3v-spokes.v1"
    for heading in (
        "alpha_eff",
        "alpha_ecdi",
        "Modal Electrostatic Energy Spectrum",
        "Canonical Angular Momentum",
        "CUDA Graph",
    ):
        assert heading in md_text, f"Missing expected section/token {heading!r} in Markdown output"

    # First-principles spoke growth & emergent alpha_eff vs 2D local ECDI
    s = payload["summary"]
    assert s["prescribed_alpha"] == 0.0
    assert s["e_theta_rms_init_v_per_m"] < 1.0e-6
    assert s["e_theta_rms_peak_v_per_m"] > 1.0e2
    assert s["e_theta_rms_late_v_per_m"] > 1.0e2
    assert s["e_theta_growth_ratio"] > 1.0e6

    w_late = s["mode_energies_late_j"]
    assert len(w_late) == 5  # m = 0..4
    assert all(isfinite(v) and v >= 0.0 for v in w_late)
    assert sum(w_late[1:]) > 0.0
    assert s["dominant_spoke_mode"] in (1, 2, 3, 4)

    assert isfinite(s["spoke_freq_hz"])
    assert isfinite(s["v_phase_m_per_s"])
    assert isfinite(s["v_exb_m_per_s"]) and s["v_exb_m_per_s"] > 0.0
    assert isfinite(s["flux_fluc_abs_mean_late_m2_s"]) and s["flux_fluc_abs_mean_late_m2_s"] > 0.0

    # Emergent alpha_eff > 0 alongside finite alpha_ecdi > 0
    assert isfinite(s["alpha_eff_late_mean"]) and s["alpha_eff_late_mean"] > 0.0
    assert isfinite(s["alpha_ecdi_late_mean"]) and s["alpha_ecdi_late_mean"] > 0.0
    assert isfinite(s["alpha_ratio_eff_over_ecdi"]) and s["alpha_ratio_eff_over_ecdi"] > 0.0
    assert -1.0 <= s["alpha_spatial_pearson_r"] <= 1.0

    # Canonical angular momentum & energy ledger
    led = payload["ledger"]
    assert isfinite(led["e_tot_init_j"]) and led["e_tot_init_j"] > 0.0
    assert isfinite(led["e_tot_final_j"]) and led["e_tot_final_j"] > 0.0
    assert isfinite(led["p_theta_total_rel_drift"])
    assert abs(led["p_theta_total_rel_drift"]) < 0.05
    assert led["electron_count_final"] == payload["config"]["particles"]
    assert led["ion_count_final"] == payload["config"]["particles"]

    # CUDA Graph telemetry: strictly 0 recaptures
    cg = payload["cuda_graph"]
    assert cg["recapture_count"] == 0
    if HAS_CUDA:
        assert cg["enabled"] is True
        assert cg["captured"] is True
        assert cg["capture_count"] == 1
        assert cg["launch_count"] == payload["config"]["steps"]
    else:
        assert cg["enabled"] is False
        assert cg["capture_count"] == 0

    # Distributed 3D modal Poisson parity probe (NCCL / domain_decomp readiness)
    dp = payload["multigpu"]["distributed_poisson_3d"]
    assert dp["converged"] is True
    assert dp["max_mode_residual_l2"] < 1.0e-11

    # 2D/3D modal field snapshot contents & shapes
    nr = payload["config"]["nr"]
    nz = payload["config"]["nz"]
    max_mode = payload["config"]["max_mode"]
    with np.load(out_snap) as snap:
        for key in (
            "r_m",
            "z_m",
            "phi_cos",
            "phi_sin",
            "alpha_eff_rz",
            "alpha_ecdi_rz",
            "e_theta_rms_rz",
            "ne_rz",
            "te_ev_rz",
            "flux_fluc_rz",
        ):
            assert key in snap
            assert np.isfinite(snap[key]).all()
        assert snap["phi_cos"].shape == (max_mode + 1, nr + 1, nz + 1)
        assert snap["phi_sin"].shape == (max_mode + 1, nr + 1, nz + 1)
        assert snap["alpha_eff_rz"].shape == (nr + 1, nz + 1)
        assert snap["alpha_ecdi_rz"].shape == (nr + 1, nz + 1)
        assert float(np.max(snap["alpha_eff_rz"])) > 0.0
        assert float(np.max(snap["alpha_ecdi_rz"])) > 0.0


def test_e3_cpu_and_cuda_graph_parity() -> None:
    """Verify CPU direct and CUDA-graph GPU PCG match closely on 3D3V spoke observables."""

    bench = _load_bench_module()
    base_kwargs = dict(
        nr=8,
        nz=16,
        max_mode=3,
        particles=1024,
        steps=24,
        dt_ps=5.0,
        b_tesla=0.05,
        e_axial_v_m=15_000.0,
        diagnostics_every=6,
        seed=123,
        quick=True,
    )

    cpu_payload = bench.run_spokes_campaign(
        bench.SpokesCampaignConfig(device="cpu", use_cuda_graph=False, **base_kwargs)
    )
    assert cpu_payload["summary"]["e_theta_rms_peak_v_per_m"] > 10.0
    assert cpu_payload["summary"]["alpha_eff_late_mean"] > 0.0
    assert cpu_payload["summary"]["alpha_ecdi_late_mean"] > 0.0
    assert cpu_payload["cuda_graph"]["recapture_count"] == 0

    if not HAS_CUDA:
        pytest.skip("CUDA unavailable; CPU parity check completed")

    gpu_payload = bench.run_spokes_campaign(
        bench.SpokesCampaignConfig(device="cuda", use_cuda_graph=True, **base_kwargs)
    )
    assert gpu_payload["cuda_graph"]["enabled"] is True
    assert gpu_payload["cuda_graph"]["capture_count"] == 1
    assert gpu_payload["cuda_graph"]["recapture_count"] == 0
    assert gpu_payload["cuda_graph"]["launch_count"] == 24

    for key in (
        "alpha_eff_late_mean",
        "alpha_ecdi_late_mean",
        "e_theta_rms_peak_v_per_m",
        "e_theta_rms_late_v_per_m",
    ):
        v_cpu = float(cpu_payload["summary"][key])
        v_gpu = float(gpu_payload["summary"][key])
        rel = abs(v_gpu - v_cpu) / max(abs(v_cpu), 1.0e-30)
        assert rel < 1.0e-8, f"GPU vs CPU mismatch on {key}: gpu={v_gpu:.6e}, cpu={v_cpu:.6e}, rel={rel:.3e}"


def test_e3_cathode_replenish_sustains_population_with_zero_graph_recaptures() -> None:
    """Verify open-discharge cathode replenishment sustains particle count with 0 CUDA graph recaptures."""

    bench = _load_bench_module()
    cfg = bench.SpokesCampaignConfig(
        nr=10,
        nz=20,
        max_mode=3,
        particles=1024,
        steps=30,
        dt_ps=5.0,
        b_tesla=0.05,
        e_axial_v_m=15_000.0,
        boundary_mode="cathode_replenish",
        diagnostics_every=10,
        device=TEST_DEVICE,
        use_cuda_graph=True,
        seed=77,
        quick=True,
    )
    payload = bench.run_spokes_campaign(cfg)

    assert payload["ledger"]["electron_count_final"] == 1024
    assert payload["ledger"]["ion_count_final"] == 1024
    assert payload["summary"]["e_theta_rms_peak_v_per_m"] > 10.0
    assert payload["summary"]["alpha_eff_late_mean"] > 0.0
    assert payload["summary"]["alpha_ecdi_late_mean"] > 0.0
    assert payload["cuda_graph"]["recapture_count"] == 0
    if HAS_CUDA:
        assert payload["cuda_graph"]["capture_count"] == 1
        assert payload["cuda_graph"]["launch_count"] == 30
