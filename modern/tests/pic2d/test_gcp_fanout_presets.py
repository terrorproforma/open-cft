"""Pure offline unit tests for GCP fan-out presets, pytest sharding, and 10 us sweep analysis."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / "modern" / "scripts"


def _load_script_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gcp_fanout = _load_script_module("opencft_gcp_fanout_testmod", SCRIPTS_DIR / "gcp_fanout.py")
analyze_10us = _load_script_module("opencft_analyze_10us_testmod", SCRIPTS_DIR / "analyze_10us_sweep.py")

VALID_DESIGNS = {"brandt2016", "brandt2016-divergent", "brandt2016-converging", "p2-divergent"}
REQUIRED_PRESET_KEYS = {"id", "label", "design", "dt_ps", "target_us", "extra_args"}
EXPECTED_LEGACY_IDS = {
    "ecsim_straight_ecdi_1us",
    "ecsim_diverging_ecdi_1us",
    "ecsim_converging_ecdi_1us",
    "ecsim_straight_ecdi_2us_dt6ps",
    "ecsim_straight_ecdi_5us",
    "ecsim_diverging_ecdi_5us",
    "ecsim_converging_ecdi_5us",
    "ecsim_diverging_bohm_5us",
    "all6_straight_ecdi_5us",
    "all6_diverging_ecdi_5us",
    "fast5_straight_ecdi_5us",
    "fast5_diverging_ecdi_5us",
    "all6_tsc_diverging_metal_5us",
    "sota_straight_10us",
    "sota_diverging_10us",
    "sota_converging_10us",
    "sota_diverging_bn_10us",
    "sota_fine50um_straight_5us",
}


# ---------------------------------------------------------------------------
# 1. Preset catalog & strict Open-CFT isolation tests
# ---------------------------------------------------------------------------


def test_presets_have_unique_ids_and_valid_schema() -> None:
    presets = gcp_fanout.DEFAULT_ECSIM_SWEEP
    assert len(presets) >= len(EXPECTED_LEGACY_IDS) + 5

    ids = [p["id"] for p in presets]
    assert len(ids) == len(set(ids)), "Duplicate preset IDs detected in DEFAULT_ECSIM_SWEEP"
    assert EXPECTED_LEGACY_IDS.issubset(set(ids)), "Existing presets must be preserved"

    for preset in presets:
        missing = REQUIRED_PRESET_KEYS - set(preset.keys())
        assert not missing, f"Preset {preset.get('id')!r} missing keys: {missing}"
        assert isinstance(preset["id"], str) and preset["id"].strip()
        assert isinstance(preset["label"], str) and preset["label"].strip()
        assert preset["design"] in VALID_DESIGNS, f"Invalid design in {preset['id']}: {preset['design']}"
        assert float(preset["dt_ps"]) > 0.0
        assert float(preset["target_us"]) > 0.0
        assert isinstance(preset["extra_args"], list)
        assert all(isinstance(arg, str) for arg in preset["extra_args"])


def test_tier1_and_tier2_presets_present_with_expected_flags() -> None:
    by_id = {p["id"]: p for p in gcp_fanout.DEFAULT_ECSIM_SWEEP}

    expected = {
        "t1_speed_diverging_1us": ("brandt2016-divergent", ["--async-sync", "--device-sync-steps", "250"]),
        "t1_speed_straight_1us": ("brandt2016", ["--async-sync", "--device-sync-steps", "250"]),
        "t1_super_diverging_1us": (
            "brandt2016-divergent",
            ["--cuda-super-particle", "--async-sync", "--device-sync-steps", "250"],
        ),
        "t2_cutcell_diverging_1us": (
            "brandt2016-divergent",
            ["--cut-cell", "--async-sync", "--device-sync-steps", "250"],
        ),
        "t2_stretched_straight_1us": (
            "brandt2016",
            ["--stretched-mesh", "--stretch-r-beta", "2.5", "--async-sync", "--device-sync-steps", "250"],
        ),
        "t2_darwin_em_straight_1us": (
            "brandt2016",
            ["--darwin-em", "--async-sync", "--device-sync-steps", "250"],
        ),
    }

    for pid, (design, required_subseq) in expected.items():
        assert pid in by_id, f"Missing Tier 1/2 preset: {pid}"
        preset = by_id[pid]
        assert preset["design"] == design
        assert preset["target_us"] == pytest.approx(1.0)
        assert preset["dielectric_epsr"] == pytest.approx(9.8)
        assert preset["cathode_preset"] == "brandt-farfield"
        extra = preset["extra_args"]
        for tok in ("--local-ecdi", "--sputtering", "--rlc-circuit", "--dsmc-nn", "--enforce-scl-see"):
            assert tok in extra, f"Full-stack flag {tok} missing from {pid}"
        # Verify contiguous flag/value subsequence appears in extra_args.
        joined = " ".join(extra)
        assert " ".join(required_subseq) in joined, f"Expected {required_subseq} in {pid}: {extra}"


def test_strict_opencft_bucket_isolation_and_no_weldsim_leakage() -> None:
    assert gcp_fanout.GCS_BUCKET == "opencft-runs-853160588996"
    assert "weldsim" not in gcp_fanout.GCS_BUCKET.lower()

    for preset in gcp_fanout.DEFAULT_ECSIM_SWEEP:
        cmd, cmd_args = gcp_fanout._build_remote_bootstrap_cmd("opencft_test.tar.gz", preset, "runs/test")
        assert cmd == ["bash", "-lc"]
        script = cmd_args[0]
        assert "/gcs/opencft-runs-853160588996/runs/test/" in script
        assert "/gcs/opencft-runs-853160588996/code/opencft_test.tar.gz" in script
        assert "weldsim" not in script.lower()

    spec = gcp_fanout._build_vertex_job_spec(
        gpu_info=gcp_fanout.GPU_SPECS["h100"],
        image_uri=f"us-central1-docker.pkg.dev/{gcp_fanout.GCP_PROJECT}/gu/gu-base@{gcp_fanout.IMAGE_DIGEST}",
        cmd=["bash", "-lc"],
        cmd_args=["echo ok"],
        timeout_s=1800,
    )
    assert spec["scheduling"]["disableRetries"] is True
    assert spec["scheduling"]["strategy"] == "SPOT"
    assert spec["scheduling"]["timeout"] == "1800s"
    env_map = {e["name"]: e["value"] for e in spec["workerPoolSpecs"][0]["containerSpec"]["env"]}
    assert env_map["WARP_CACHE_PATH"] == "/tmp/warp_cache"
    assert "weldsim" not in json.dumps(spec).lower()


# ---------------------------------------------------------------------------
# 2. Pytest sharding & offline dry-run tests
# ---------------------------------------------------------------------------


def test_discover_and_shard_pic2d_tests_disjoint_complete_and_balanced() -> None:
    discovered = gcp_fanout.discover_pic2d_test_files(repo_root=REPO_ROOT)
    assert len(discovered) >= 10
    assert "modern/tests/pic2d/test_gcp_fanout_presets.py" in discovered
    assert discovered == sorted(discovered)

    for num_shards in (1, 2, 3, 4, 7, 8, len(discovered), len(discovered) + 3):
        shards = gcp_fanout.shard_test_files(discovered, num_shards)
        assert len(shards) == num_shards

        flat = [item for shard in shards for item in shard]
        # Disjoint & zero duplicates
        assert len(flat) == len(set(flat))
        # 100% coverage
        assert set(flat) == set(discovered)
        # Balanced sizes
        lengths = [len(s) for s in shards]
        assert max(lengths) - min(lengths) <= 1

    # Deterministic regardless of input order
    reversed_shards = gcp_fanout.shard_test_files(list(reversed(discovered)), 4)
    assert reversed_shards == gcp_fanout.shard_test_files(discovered, 4)

    with pytest.raises(ValueError):
        gcp_fanout.shard_test_files(discovered, 0)
    with pytest.raises(ValueError):
        gcp_fanout.shard_test_files(discovered, -2)
    with pytest.raises(ValueError):
        gcp_fanout.shard_test_files(["a.py", "a.py"], 2)


def test_submit_and_test_gpu_dry_run_offline_without_gcloud(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_gcloud(*_args: Any, **_kwargs: Any) -> str:
        raise AssertionError("gcloud must never be invoked during --dry-run")

    monkeypatch.setattr(gcp_fanout, "_run_gcloud", _forbid_gcloud)
    monkeypatch.setattr(gcp_fanout, "package_and_upload_code", _forbid_gcloud)

    # 1) Simulation submit --dry-run
    sim_manifest_path = tmp_path / "sim_dryrun.json"
    gcp_fanout.main([
        "submit",
        "--gpu", "h100",
        "--region", "us-central1",
        "--cases", "t1_speed_diverging_1us,t2_cutcell_diverging_1us",
        "--timeout-s", "1800",
        "--manifest", str(sim_manifest_path),
        "--dry-run",
    ])
    sim_manifest = json.loads(sim_manifest_path.read_text(encoding="utf-8"))
    assert sim_manifest["dry_run"] is True
    assert sim_manifest["bucket"] == "opencft-runs-853160588996"
    assert [j["id"] for j in sim_manifest["jobs"]] == ["t1_speed_diverging_1us", "t2_cutcell_diverging_1us"]
    assert "weldsim" not in sim_manifest_path.read_text(encoding="utf-8").lower()

    # 2) Parallel GPU pytest --dry-run
    pytest_manifest_path = tmp_path / "pytest_dryrun.json"
    gcp_fanout.main([
        "test-gpu",
        "--gpu", "a100",
        "--region", "us-central1",
        "--shards", "4",
        "--run-id", "ci_test_001",
        "--manifest", str(pytest_manifest_path),
        "--dry-run",
    ])
    pm = json.loads(pytest_manifest_path.read_text(encoding="utf-8"))
    assert pm["mode"] == "pytest"
    assert pm["dry_run"] is True
    assert pm["bucket"] == "opencft-runs-853160588996"
    assert pm["run_prefix"] == "pytest-runs/ci_test_001"
    assert len(pm["jobs"]) == 4

    all_sharded_files: list[str] = []
    for idx, job in enumerate(pm["jobs"]):
        assert job["gcs_dir"] == f"gs://opencft-runs-853160588996/pytest-runs/ci_test_001/shard_{idx:02d}_of_04"
        script = job["spec"]["workerPoolSpecs"][0]["containerSpec"]["args"][0]
        assert "--junitxml=/tmp/pytest_out/junit.xml" in script
        assert "summary.json" in script
        assert f"/gcs/opencft-runs-853160588996/pytest-runs/ci_test_001/shard_{idx:02d}_of_04" in script
        assert "weldsim" not in script.lower()
        all_sharded_files.extend(job["test_files"])

    discovered = gcp_fanout.discover_pic2d_test_files(repo_root=REPO_ROOT)
    assert len(all_sharded_files) == len(set(all_sharded_files)) == len(discovered)
    assert set(all_sharded_files) == set(discovered)


# ---------------------------------------------------------------------------
# 3. 10 us sweep analyzer tests (FFT breathing mode + steady-state metrics)
# ---------------------------------------------------------------------------


def _write_synthetic_case(
    case_dir: Path,
    *,
    t_end_us: float = 10.0,
    dt_ns: float = 16.0,
    i_anode_mean_ma: float = 20.0,
    i_anode_freq_khz: float = 250.0,
    i_anode_mod_amp: float = 0.25,
    thrust_mean_mn: float = 0.008,
    thrust_freq_khz: float = 500.0,
    thrust_mod_amp: float = 0.15,
    isp_s: float = 340.0,
    i_beam_ma: float = 12.5,
    div90_deg: float = 44.0,
    peak_te_ev: float = 28.5,
    ecdi_alpha_max: float = 0.62,
    v_anode_v: float = 399.2,
    peak_erosion_mm_khr: float = 0.20,
    peak_erosion_z_mm: float = 13.4,
    include_lifetime: bool = True,
    state: str = "completed",
) -> None:
    case_dir.mkdir(parents=True, exist_ok=True)
    times_ns = np.arange(dt_ns, t_end_us * 1e3 + 0.5 * dt_ns, dt_ns, dtype=np.float64)
    lines: list[str] = []
    for idx, t_ns in enumerate(times_ns):
        t_s = t_ns * 1.0e-9
        i_anode = i_anode_mean_ma * (1.0 + i_anode_mod_amp * np.sin(2.0 * np.pi * i_anode_freq_khz * 1e3 * t_s))
        thrust = thrust_mean_mn * (1.0 + thrust_mod_amp * np.sin(2.0 * np.pi * thrust_freq_khz * 1e3 * t_s))
        row: dict[str, Any] = {
            "step": (idx + 1) * 4000,
            "time_ns": round(float(t_ns), 3),
            "thrust_mn": float(thrust),
            "isp_s": float(isp_s),
            "i_anode_ma": float(i_anode),
            "i_beam_ma": float(i_beam_ma),
            "div90_deg": float(div90_deg),
            "peak_te_ev": float(peak_te_ev),
            "ecdi_alpha_max": float(ecdi_alpha_max),
            "v_anode_v": float(v_anode_v),
            "sputter_material": "Al2O3",
            "peak_erosion_mm_khr": float(peak_erosion_mm_khr),
            "peak_erosion_z_mm": float(peak_erosion_z_mm),
            "steps_per_s": 495.0,
        }
        if include_lifetime:
            row["lifetime_hr"] = round(1000.0 / peak_erosion_mm_khr, 1)
        lines.append(json.dumps(row))
    (case_dir / "telemetry.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (case_dir / "status.json").write_text(
        json.dumps({"state": state, "target_ns": 10000.0, "steps_per_s": 495.0}),
        encoding="utf-8",
    )


def test_breathing_mode_fft_exact_frequency_and_modulation_depth() -> None:
    t_ns = np.arange(2000.0, 10000.1, 16.0, dtype=np.float64)
    t_s = t_ns * 1.0e-9

    # Test both integer-cycle (250 kHz, 500 kHz) and non-integer-cycle (375 kHz) signals
    for f_khz, amp, expected_pp_pct in [(250.0, 0.25, 50.0), (375.0, 0.10, 20.0), (500.0, 0.15, 30.0)]:
        sig = 10.0 * (1.0 + amp * np.sin(2.0 * np.pi * f_khz * 1e3 * t_s))
        res = analyze_10us.compute_breathing_mode_fft(t_ns, sig, t_start_us=2.0, t_end_us=10.0)
        assert res["dominant_freq_khz"] == pytest.approx(f_khz, rel=0.01)
        assert res["pp_mod_pct"] == pytest.approx(expected_pp_pct, abs=0.5)
        assert res["n_samples"] == t_ns.size

    # Constant signal yields 0 kHz and 0% modulation
    const_res = analyze_10us.compute_breathing_mode_fft(t_ns, np.full_like(t_ns, 12.3), t_start_us=2.0, t_end_us=10.0)
    assert const_res["dominant_freq_khz"] == 0.0
    assert const_res["pp_mod_pct"] == 0.0


def test_analyze_10us_sweep_3_and_4_cases_and_cli_outputs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    results_dir = tmp_path / "gcp_sota_10us_results"

    # Populate 3 completed cases first (400 kHz / 600 kHz give exact integer cycles over 5-10 us
    # and non-integer cycles over 2-10 us, verifying both steady-state mean and windowed FFT)
    _write_synthetic_case(
        results_dir / "sota_straight_10us",
        i_anode_mean_ma=22.0,
        i_anode_freq_khz=400.0,
        i_anode_mod_amp=0.20,
        thrust_mean_mn=0.009,
        thrust_freq_khz=600.0,
        thrust_mod_amp=0.10,
        isp_s=380.0,
        i_beam_ma=14.0,
        div90_deg=61.6,
        peak_te_ev=31.0,
        ecdi_alpha_max=0.55,
        v_anode_v=399.8,
        peak_erosion_mm_khr=0.075,
        peak_erosion_z_mm=13.7,
        include_lifetime=False,  # exercises 1000 / peak_erosion_mm_khr fallback
    )
    _write_synthetic_case(
        results_dir / "sota_diverging_10us",
        i_anode_mean_ma=18.0,
        i_anode_freq_khz=375.0,
        i_anode_mod_amp=0.15,
        thrust_mean_mn=0.004,
        thrust_freq_khz=250.0,
        thrust_mod_amp=0.25,
        isp_s=170.0,
        i_beam_ma=9.5,
        div90_deg=44.1,
        peak_te_ev=24.0,
        ecdi_alpha_max=0.48,
        v_anode_v=399.5,
        peak_erosion_mm_khr=0.170,
        peak_erosion_z_mm=12.2,
    )
    _write_synthetic_case(
        results_dir / "sota_diverging_bn_10us",
        i_anode_mean_ma=19.5,
        i_anode_freq_khz=300.0,
        i_anode_mod_amp=0.12,
        thrust_mean_mn=0.0046,
        thrust_freq_khz=400.0,
        thrust_mod_amp=0.18,
        isp_s=195.0,
        i_beam_ma=10.8,
        div90_deg=42.7,
        peak_te_ev=26.2,
        ecdi_alpha_max=0.51,
        v_anode_v=399.1,
        peak_erosion_mm_khr=0.211,
        peak_erosion_z_mm=11.9,
    )

    summary3 = analyze_10us.analyze_sweep_directory(results_dir)
    assert summary3["cases_total"] == 3
    assert summary3["cases_completed"] == 3

    by_id = {c["case_id"]: c for c in summary3["cases"]}
    straight = by_id["sota_straight_10us"]
    ss = straight["steady_state"]
    assert ss["thrust_mn"] == pytest.approx(0.009, abs=1e-4)
    assert ss["thrust_un"] == pytest.approx(9.0, abs=0.1)
    assert ss["isp_s"] == pytest.approx(380.0, abs=1e-6)
    assert ss["i_anode_ma"] == pytest.approx(22.0, abs=0.1)
    assert ss["i_beam_ma"] == pytest.approx(14.0, abs=1e-6)
    assert ss["div90_deg"] == pytest.approx(61.6, abs=1e-6)
    assert ss["peak_te_ev"] == pytest.approx(31.0, abs=1e-6)
    assert ss["ecdi_alpha_max"] == pytest.approx(0.55, abs=1e-6)
    assert ss["v_anode_v"] == pytest.approx(399.8, abs=1e-6)
    assert ss["peak_erosion_mm_khr"] == pytest.approx(0.075, abs=1e-6)
    assert ss["peak_erosion_z_mm"] == pytest.approx(13.7, abs=1e-6)
    assert ss["lifetime_hr"] == pytest.approx(1000.0 / 0.075, rel=1e-3)

    bm = straight["breathing_mode"]
    assert bm["i_anode_ma"]["dominant_freq_khz"] == pytest.approx(400.0, rel=0.01)
    assert bm["i_anode_ma"]["pp_mod_pct"] == pytest.approx(40.0, abs=0.5)
    assert bm["thrust_mn"]["dominant_freq_khz"] == pytest.approx(600.0, rel=0.01)
    assert bm["thrust_mn"]["pp_mod_pct"] == pytest.approx(20.0, abs=0.5)

    # Add a 4th in-progress case that hasn't reached 5 us yet and run full CLI
    _write_synthetic_case(
        results_dir / "sota_converging_10us",
        t_end_us=3.8,
        state="running",
        i_anode_mean_ma=15.0,
        thrust_mean_mn=0.002,
        peak_erosion_mm_khr=0.50,
        peak_erosion_z_mm=3.1,
    )
    out_json = tmp_path / "summary.json"
    rc = analyze_10us.main(["--results-dir", str(results_dir), "--out-json", str(out_json)])
    assert rc == 0

    stdout_md = capsys.readouterr().out
    assert "## 10 µs SOTA Sweep Analysis (`3/4` completed)" in stdout_md
    assert "`sota_straight_10us`" in stdout_md
    assert "`sota_diverging_10us`" in stdout_md
    assert "`sota_diverging_bn_10us`" in stdout_md
    assert "`sota_converging_10us`" in stdout_md
    assert "Breathing-Mode FFT" in stdout_md

    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["cases_total"] == 4
    assert saved["cases_completed"] == 3
    conv = next(c for c in saved["cases"] if c["case_id"] == "sota_converging_10us")
    assert conv["completed"] is False
    assert conv["window_fallback"] is True
    assert conv["steady_state"]["lifetime_hr"] == pytest.approx(2000.0, abs=1.0)
