"""Tests for Community Benchmark #1: Thermal Plasma Energy Conservation & Finite-Grid Heating.

Verifies:
1. Quiet-start thermal plasma setup achieves exact target ``dx / lambda_D``,
   ``omega_pe * dt <= 0.2``, exact initial electron temperature ``T_e0``, and safe CFL.
2. At severe Debye under-resolution (``dx / lambda_D in {15, 30}``), Open-CFT's
   Explicit CIC exhibits clear finite-grid numerical heating, Explicit TSC reduces
   heating, Lewis EC + TSC suppresses grid heating cleanly, and Exact ECsim-MG
   conserves total discrete energy to ``< 1e-10`` with zero numerical heating.
3. The CLI ``--quick`` mode writes valid structured JSON and publication-ready
   Markdown summary output.
4. Optional fast CUDA smoke test verifies device-resident Warp execution matches
   CPU heating suppression and machine-precision ECsim-MG energy conservation.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cft_revival.pic2d.models import PIC2DValidationError
from cft_revival.pic2d.warp_backend import device_available, warp_available

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "bench_paper_energy_conservation.py"


def _load_bench_module() -> Any:
    name = "bench_paper_energy_conservation"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _has_cuda() -> bool:
    return warp_available() and device_available("cuda:0")


def test_thermal_plasma_setup_exact_debye_ratio_and_cfl() -> None:
    bench = _load_bench_module()
    for dx_ld in (5.0, 15.0, 30.0):
        setup = bench.build_thermal_plasma_setup(
            dx_over_lambda_d=dx_ld, nr=8, nz=16, ppc_r=4, ppc_z=4, te0_ev=1.0, omega_pe_dt=0.2, seed=42
        )
        dx = max(setup.grid.dr_m, setup.grid.dz_m)
        assert dx / setup.lambda_d0_m == pytest.approx(dx_ld, rel=1.0e-12)
        assert setup.omega_pe_rad_per_s * setup.dt_s == pytest.approx(0.2, rel=1.0e-12)
        assert setup.omega_pe_dt <= 0.2
        assert setup.cfl_initial < 0.1
        ek0 = bench.nonrelativistic_kinetic_energy_j(setup.electron_species, setup.initial_electrons)
        te0_check = bench._temperature_ev(ek0, setup.electron_species, setup.n_particles)
        assert te0_check == pytest.approx(1.0, rel=1.0e-12)

    with pytest.raises(PIC2DValidationError):
        bench.build_thermal_plasma_setup(dx_over_lambda_d=0.0)
    with pytest.raises(PIC2DValidationError):
        bench.build_thermal_plasma_setup(dx_over_lambda_d=15.0, omega_pe_dt=0.0)


@pytest.mark.parametrize("dx_over_ld", [15.0, 30.0])
def test_high_dx_over_ld_heating_suppression_ladder_cpu(dx_over_ld: float) -> None:
    """At dx / lambda_D in {15, 30}, Explicit CIC suffers strong finite-grid heating
    whereas Lewis EC + TSC and Exact ECsim-MG eliminate grid heating and conserve energy.
    """

    bench = _load_bench_module()
    steps = 250
    common = {
        "dx_over_lambda_d": dx_over_ld,
        "device": "cpu",
        "steps": steps,
        "nr": 8,
        "nz": 16,
        "ppc_r": 4,
        "ppc_z": 4,
        "te0_ev": 1.0,
        "omega_pe_dt": 0.2,
        "sample_every": 25,
        "seed": 42,
    }

    rec_cic = bench.run_single_case(scheme="explicit_cic", **common)
    rec_tsc = bench.run_single_case(scheme="explicit_tsc", **common)
    rec_ec_tsc = bench.run_single_case(scheme="lewis_ec_tsc", **common)
    rec_ecsim = bench.run_single_case(scheme="exact_ecsim_mg", **common)

    # 1. Explicit CIC exhibits unmistakable finite-grid numerical heating (> +50% at dx/lambda_D >= 15)
    assert rec_cic["final_rel_energy_drift"] > 0.50
    assert rec_cic["final_frac_temp_heating"] > 0.40

    # 2. Explicit TSC (order 2) strongly reduces heating relative to Explicit CIC, yet still heats
    assert 0.05 < rec_tsc["final_rel_energy_drift"] < 0.5 * rec_cic["final_rel_energy_drift"]
    assert rec_tsc["final_frac_temp_heating"] > 0.02

    # 3. Lewis EC + TSC eliminates finite-grid heating and keeps energy drift < 5e-3
    assert rec_ec_tsc["max_abs_rel_energy_drift"] < 5.0e-3
    assert rec_ec_tsc["final_frac_temp_heating"] <= 0.01

    # 4. Exact ECsim-MG maintains machine-precision energy conservation (< 1e-10) and zero heating
    assert rec_ecsim["max_abs_rel_energy_drift"] < 1.0e-10
    assert abs(rec_ecsim["final_rel_energy_drift"]) < 1.0e-10
    assert rec_ecsim["final_frac_temp_heating"] <= 0.0
    assert rec_ecsim["max_frac_temp_heating"] <= 1.0e-10

    # All CFL numbers stay finite and safe
    for rec in (rec_cic, rec_tsc, rec_ec_tsc, rec_ecsim):
        assert np.isfinite(rec["final_etot_j"])
        assert rec["cfl_max"] < 0.5


def test_cli_quick_mode_produces_valid_json_and_markdown(tmp_path: Path) -> None:
    """CLI --quick mode writes valid structured JSON and Markdown summary outputs."""

    bench = _load_bench_module()

    # Verify default --quick argument handling resolves to 500 steps (fast verification mode)
    parser = bench.build_arg_parser()
    parsed = parser.parse_args(["--quick"])
    assert parsed.quick is True
    assert parsed.steps is None

    out_json = tmp_path / "energy_conservation.json"
    out_md = tmp_path / "energy_conservation.md"

    rc = bench.main(
        [
            "--device",
            "cpu",
            "--quick",
            "--steps",
            "150",
            "--dx-over-ld",
            "5,15,30",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
            "--quiet",
        ]
    )
    assert rc == 0
    assert out_json.is_file()
    assert out_md.is_file()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["benchmark"] == "open_cft_pic_paper_community_benchmark_1_energy_conservation"
    assert payload["config"]["device"] == "cpu"
    assert payload["config"]["quick"] is True
    assert payload["config"]["steps"] == 150
    assert payload["config"]["dx_over_lambda_d"] == [5.0, 15.0, 30.0]
    assert len(payload["runs"]) == 12  # 3 dx/lambda_D x 4 schemes

    by_key = {(r["dx_over_lambda_d"], r["scheme"]): r for r in payload["runs"]}
    for dx_ld in (5.0, 15.0, 30.0):
        for scheme in bench.DEFAULT_SCHEMES:
            rec = by_key[(dx_ld, scheme)]
            for key in (
                "e0_j",
                "final_ek_j",
                "final_ef_j",
                "final_etot_j",
                "final_rel_energy_drift",
                "max_abs_rel_energy_drift",
                "final_frac_temp_heating",
                "wall_time_s",
                "series",
            ):
                assert key in rec
            assert len(rec["series"]) >= 2
            assert rec["series"][0]["step"] == 0
            assert rec["series"][-1]["step"] == 150
            for pt in rec["series"]:
                assert set(pt.keys()) >= {
                    "step",
                    "E_k_j",
                    "E_f_j",
                    "E_tot_j",
                    "rel_energy_drift",
                    "T_e_ev",
                    "frac_temp_heating",
                }

    # Exact ECsim-MG conserves energy to < 1e-10 across all dx/lambda_D in CLI output
    for dx_ld in (5.0, 15.0, 30.0):
        assert by_key[(dx_ld, "exact_ecsim_mg")]["max_abs_rel_energy_drift"] < 1.0e-10
    assert by_key[(30.0, "explicit_cic")]["final_rel_energy_drift"] > 0.50

    md_text = out_md.read_text(encoding="utf-8")
    assert "## Summary Table" in md_text
    assert "| `dx / lambda_D` | Solver Scheme |" in md_text
    assert "Explicit CIC (MC)" in md_text
    assert "Explicit TSC (MC)" in md_text
    assert "Lewis EC + TSC" in md_text
    assert "Exact ECsim-MG" in md_text


@pytest.mark.skipif(not _has_cuda(), reason="CUDA Warp device unavailable")
def test_cuda_short_energy_conservation_smoke() -> None:
    """Fast (< 2s) CUDA Warp verification of finite-grid heating vs Exact ECsim-MG conservation."""

    bench = _load_bench_module()
    common = {
        "dx_over_lambda_d": 15.0,
        "device": "cuda",
        "steps": 40,
        "nr": 8,
        "nz": 16,
        "ppc_r": 4,
        "ppc_z": 4,
        "te0_ev": 1.0,
        "omega_pe_dt": 0.2,
        "sample_every": 20,
        "seed": 42,
    }
    rec_cic = bench.run_single_case(scheme="explicit_cic", **common)
    rec_ec_tsc = bench.run_single_case(scheme="lewis_ec_tsc", **common)
    rec_ecsim = bench.run_single_case(scheme="exact_ecsim_mg", **common)

    assert rec_cic["final_rel_energy_drift"] > 0.05
    assert rec_ec_tsc["max_abs_rel_energy_drift"] < 5.0e-3
    assert rec_ecsim["max_abs_rel_energy_drift"] < 1.0e-10
    assert rec_ecsim["final_frac_temp_heating"] <= 0.0
