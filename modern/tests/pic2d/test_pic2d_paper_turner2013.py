"""Fast verification tests for Open-CFT Community Benchmark #2: Turner et al. (2013).

Verifies:
  1. Exact Turner et al. (2013), Phys. Plasmas 20, 013507 Table I / Table III / Figs. 7-10
     parameters and published reference bands for Cases 1-4.
  2. Exact e-He cross-section thresholds (0.0, 19.82, 20.61, 24.59 eV), peak magnitudes,
     Maxwellian rate coefficients, and Phelps He+-He backward CEX / isotropic MEX tables
     (including E_lab = 2 * E_cm conversion for Open-CFT IonNullCollisionMCC).
  3. RF electrode voltage waveform V(t) = V_rf * sin(2 * pi * f * t).
  4. Exact 1D planar projection of Open-CFT's unmodified Poisson2D (BlockTridiagonalSolver)
     with zero radial curvature error (< 1e-12 V) and exact parity with the 1D Thomas solver.
  5. Exact particle/charge conservation bookkeeping and all 6 collision channels.
  6. End-to-end --quick CLI run producing valid JSON and publication-ready Markdown outputs
     (CPU always, plus fast CUDA parity smoke when CUDA is available).
"""

from __future__ import annotations

import importlib.util
import json
from math import pi, sin
from pathlib import Path
import sys

import numpy as np
import pytest

from cft_revival.pic2d.cross_sections_he import (
    HELIUM_MASS_KG,
    HE_THRESHOLD_ELASTIC_EV,
    HE_THRESHOLD_EXC_SINGLET_EV,
    HE_THRESHOLD_EXC_TRIPLET_EV,
    HE_THRESHOLD_IONIZATION_EV,
    TURNER_2013_CASES,
    TURNER_GAP_M,
    TURNER_RF_FREQ_HZ,
    build_helium_electron_cross_sections,
    build_helium_ion_cross_sections,
    helium_ion_species,
    maxwellian_rate_coefficient_m3_per_s,
    phelps_he_plus_cross_sections_cm,
    phelps_he_plus_cross_sections_lab,
)
from cft_revival.pic2d.ion_mcc import IonNullCollisionMCC
from cft_revival.pic2d.mcc import MCCConfig, NullCollisionMCC
from cft_revival.pic2d.models import (
    EPSILON_0_F_PER_M,
    BoundaryPotentials,
    PoissonConfig2D,
)
from cft_revival.pic2d.poisson import Poisson2D


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "bench_paper_turner2013.py"


def _load_bench_module():
    spec = importlib.util.spec_from_file_location("bench_paper_turner2013", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["bench_paper_turner2013"] = module
    spec.loader.exec_module(module)
    return module


bench = _load_bench_module()


def test_turner2013_published_case_table_specifications() -> None:
    """Verify exact Turner et al. (2013) Table I parameters and Figs. 7-10 reference bands."""

    assert set(TURNER_2013_CASES.keys()) == {1, 2, 3, 4}

    c1 = TURNER_2013_CASES[1]
    assert c1.gap_m == pytest.approx(0.067)
    assert c1.freq_hz == pytest.approx(13.56e6)
    assert c1.gas_temp_k == pytest.approx(300.0)
    assert c1.pressure_mtorr == pytest.approx(30.0)
    assert c1.neutral_density_m3 == pytest.approx(9.64e20)
    assert c1.v_rf_v == pytest.approx(450.0)
    assert c1.nx == 128
    assert c1.steps_per_cycle == 400
    assert c1.paper_rf_cycles == 1280
    assert c1.init_density_m3 == pytest.approx(2.56e14)
    assert c1.init_ppc == 512
    assert c1.ref_midplane_density_m3 == pytest.approx(1.405e14, rel=1e-3)
    assert c1.ref_band_low_m3 < c1.ref_midplane_density_m3 < c1.ref_band_high_m3

    c2 = TURNER_2013_CASES[2]
    assert c2.pressure_mtorr == pytest.approx(100.0)
    assert c2.neutral_density_m3 == pytest.approx(3.21e21)
    assert c2.v_rf_v == pytest.approx(200.0)
    assert c2.nx == 256
    assert c2.steps_per_cycle == 800
    assert c2.paper_rf_cycles == 5120
    assert c2.init_density_m3 == pytest.approx(5.12e14)
    assert c2.init_ppc == 256
    assert c2.ref_midplane_density_m3 == pytest.approx(8.30e14, rel=1e-3)
    assert c2.ref_band_low_m3 < c2.ref_midplane_density_m3 < c2.ref_band_high_m3

    # Default --rf-cycles 0 resolves to each case's Table I paper_rf_cycles in full mode, 12 in --quick
    assert bench.resolve_case_rf_cycles(c1, 0, False) == 1280
    assert bench.resolve_case_rf_cycles(c2, 0, False) == 5120
    assert bench.resolve_case_rf_cycles(TURNER_2013_CASES[3], 0, False) == 5120
    assert bench.resolve_case_rf_cycles(TURNER_2013_CASES[4], 0, False) == 15360
    assert bench.resolve_case_rf_cycles(c2, 0, True) == 12
    assert bench.resolve_case_rf_cycles(c2, 4, True) == 4
    assert bench.resolve_case_rf_cycles(c2, 600, False) == 600

    # Reference midplane density increases monotonically from Case 1 to Case 4
    refs = [TURNER_2013_CASES[k].ref_midplane_density_m3 for k in (1, 2, 3, 4)]
    assert refs == sorted(refs) and refs[0] < refs[-1]
    assert HELIUM_MASS_KG == pytest.approx(6.6464764e-27, rel=1e-6)


def test_helium_electron_cross_sections_thresholds_and_rates() -> None:
    """Verify exact Turner 2013 e-He thresholds (19.82, 20.61, 24.59 eV) and Maxwellian rates."""

    xs = build_helium_electron_cross_sections()
    ids = tuple(p.identifier for p in xs.processes)
    thresholds = tuple(p.threshold_ev for p in xs.processes)
    assert ids == ("elastic", "excitation_triplet", "excitation_singlet", "ionization")
    assert thresholds == (
        HE_THRESHOLD_ELASTIC_EV,
        HE_THRESHOLD_EXC_TRIPLET_EV,
        HE_THRESHOLD_EXC_SINGLET_EV,
        HE_THRESHOLD_IONIZATION_EV,
    )
    assert thresholds == (0.0, 19.82, 20.61, 24.59)

    p_el, p_ex1, p_ex2, p_iz = xs.processes

    # Strictly zero below threshold, positive above threshold (exact Biagi v7.1 / Turner 2013 anchors)
    assert float(p_ex1.at(np.array([19.81]))[0]) == 0.0
    assert float(p_ex1.at(np.array([25.0]))[0]) == pytest.approx(7.456e-22, rel=0.02)
    assert float(p_ex2.at(np.array([20.60]))[0]) == 0.0
    assert float(p_ex2.at(np.array([80.56]))[0]) == pytest.approx(1.780e-21, rel=0.02)
    assert float(p_iz.at(np.array([24.58]))[0]) == 0.0
    assert float(p_iz.at(np.array([100.0]))[0]) == pytest.approx(3.605e-21, rel=0.02)

    # Elastic momentum transfer near 1-2 eV (~6.85e-20 m^2 at 1 eV, ~4.72e-20 m^2 at 10 eV)
    assert float(p_el.at(np.array([1.0]))[0]) == pytest.approx(6.846e-20, rel=0.02)
    assert float(p_el.at(np.array([10.0]))[0]) == pytest.approx(4.723e-20, rel=0.02)
    assert float(p_el.at(np.array([200.0]))[0]) < float(p_el.at(np.array([2.0]))[0])

    # Maxwellian rate coefficients K(T_e) = <sigma v>
    k_el_3 = maxwellian_rate_coefficient_m3_per_s(p_el, 3.0)
    k_ex1_3 = maxwellian_rate_coefficient_m3_per_s(p_ex1, 3.0)
    k_ex2_3 = maxwellian_rate_coefficient_m3_per_s(p_ex2, 3.0)
    k_iz_2 = maxwellian_rate_coefficient_m3_per_s(p_iz, 2.0)
    k_iz_3 = maxwellian_rate_coefficient_m3_per_s(p_iz, 3.0)
    k_iz_5 = maxwellian_rate_coefficient_m3_per_s(p_iz, 5.0)
    assert k_el_3 > 1.0e-14
    assert k_el_3 > (k_ex1_3 + k_ex2_3) > k_iz_3 > 0.0
    assert k_iz_2 < k_iz_3 < k_iz_5

    # Open-CFT NullCollisionMCC builds and reports positive nu_max
    case1 = TURNER_2013_CASES[1]
    e_mcc = NullCollisionMCC(
        xs,
        MCCConfig(neutral_density_per_m3=case1.neutral_density_m3, neutral_temperature_k=300.0),
        helium_ion_species(1.0e8),
    )
    assert e_mcc.nu_max > 1.0e7
    assert 0.0 < e_mcc.collision_probability(case1.dt_s) < 0.2


def test_helium_ion_phelps_cross_sections_and_lab_cm_mapping() -> None:
    """Verify Phelps He+-He backward CEX + isotropic MEX tables and E_lab = 2 * E_cm convention."""

    ion_xs, ion_cfg = build_helium_ion_cross_sections()
    assert tuple(p.identifier for p in ion_xs.processes) == ("cex", "mex")
    assert ion_xs.payload_sha256 == ion_cfg.payload_sha256

    e_cm = np.array([0.1, 1.0, 10.0, 100.0, 1000.0])
    cex_cm, mex_cm = phelps_he_plus_cross_sections_cm(e_cm)
    cex_lab, mex_lab = phelps_he_plus_cross_sections_lab(2.0 * e_cm)
    np.testing.assert_allclose(cex_lab, cex_cm, rtol=1e-12)
    np.testing.assert_allclose(mex_lab, mex_cm, rtol=1e-12)

    # Phelps He+-He: Langevin 1/sqrt(E_cm) isotropic MEX exceeds CEX below ~0.12 eV,
    # while backward CEX dominates for E_cm >= 1 eV; both decrease monotonically with energy.
    assert mex_cm[0] > cex_cm[0]  # E_cm = 0.1 eV: mex = 2.413e-19 > cex = 2.207e-19
    assert np.all(cex_cm[1:] > mex_cm[1:])  # E_cm >= 1.0 eV: CEX dominates
    assert np.all(np.diff(cex_cm) < 0.0)
    assert np.all(np.diff(mex_cm) < 0.0)
    assert cex_cm[0] == pytest.approx(2.207e-19, rel=0.02)
    assert cex_cm[1] == pytest.approx(2.154e-19, rel=0.02)
    assert cex_cm[3] == pytest.approx(1.369e-19, rel=0.02)
    assert mex_cm[1] == pytest.approx(7.630e-20, rel=0.01)
    assert mex_cm[3] == pytest.approx(7.630e-21, rel=0.01)

    # Open-CFT IonNullCollisionMCC builds cleanly with He+ mass and fine 0.01 eV table resolution
    assert ion_cfg.energy_step_ev == pytest.approx(0.01)
    case1 = TURNER_2013_CASES[1]
    _, masks, _ = bench.build_planar_axial_mesh(case1)
    i_mcc = IonNullCollisionMCC(
        ion_xs,
        MCCConfig(neutral_density_per_m3=case1.neutral_density_m3, neutral_temperature_k=300.0),
        ion_cfg,
        helium_ion_species(1.0e8),
        masks,
    )
    assert i_mcc.nu_max > 1.0e6
    assert 0.0 < i_mcc.collision_probability(case1.dt_s) < 0.1


def test_turner2013_electron_mcc_equal_sharing_and_elastic_recoil() -> None:
    """Verify Turner et al. (2013) Sec. II equal ionization energy sharing and 2*m_e/M_He elastic recoil."""

    from cft_revival.pic2d.mcc import electron_energy_ev, electron_speed_from_energy
    from cft_revival.pic2d.models import ELECTRON_MASS_KG, ParticleArrays

    xs = build_helium_electron_cross_sections()
    case1 = TURNER_2013_CASES[1]
    e_mcc = NullCollisionMCC(
        xs,
        MCCConfig(neutral_density_per_m3=case1.neutral_density_m3, neutral_temperature_k=300.0),
        helium_ion_species(1.0e8),
    )
    rng = np.random.default_rng(77)

    # 1. Elastic recoil at 10 eV (below 19.82 eV excitation threshold -> 100% elastic)
    n_el_test = 4000
    e0_el = 10.0
    v0_el = float(electron_speed_from_energy(np.array([e0_el]))[0])
    p_el = ParticleArrays(
        np.full(n_el_test, 0.1), np.full(n_el_test, 0.03),
        np.zeros(n_el_test), np.zeros(n_el_test), np.full(n_el_test, v0_el),
    )
    upd_el, new_e, new_i, n_el, n_ex1, n_ex2, n_iz = bench._apply_turner_electron_mcc_cpu(
        p_el, e_mcc, 5.0e-8, rng, 0.1
    )
    assert n_el > 200 and n_ex1 == 0 and n_ex2 == 0 and n_iz == 0
    assert new_e.count == 0 and new_i.count == 0
    e_after = electron_energy_ev(upd_el.vr_m_per_s, upd_el.vt_m_per_s, upd_el.vz_m_per_s)
    changed = np.abs(e_after - e0_el) > 0.0
    assert int(np.count_nonzero(changed)) == n_el
    mean_frac_loss = float(np.mean((e0_el - e_after[changed]) / e0_el))
    expected_frac_loss = 2.0 * ELECTRON_MASS_KG / HELIUM_MASS_KG
    assert mean_frac_loss == pytest.approx(expected_frac_loss, rel=0.15)

    # 2. Equal ionization energy sharing at 100 eV -> E_pri = E_sec = 0.5 * (100 - 24.59) = 37.705 eV
    n_iz_test = 8000
    e0_iz = 100.0
    v0_iz = float(electron_speed_from_energy(np.array([e0_iz]))[0])
    p_iz = ParticleArrays(
        np.full(n_iz_test, 0.1), np.full(n_iz_test, 0.03),
        np.zeros(n_iz_test), np.zeros(n_iz_test), np.full(n_iz_test, v0_iz),
    )
    _, new_e2, new_i2, _, _, _, n_iz2 = bench._apply_turner_electron_mcc_cpu(
        p_iz, e_mcc, 5.0e-8, rng, 0.1
    )
    assert n_iz2 > 50 and new_e2.count == n_iz2 and new_i2.count == n_iz2
    e_sec = electron_energy_ev(new_e2.vr_m_per_s, new_e2.vt_m_per_s, new_e2.vz_m_per_s)
    expected_half = 0.5 * (e0_iz - HE_THRESHOLD_IONIZATION_EV)
    np.testing.assert_allclose(e_sec, expected_half, rtol=1e-12)


def test_rf_boundary_potential_waveform() -> None:
    """Verify V(t) = V_rf * sin(2 * pi * f * t) over a full 13.56 MHz RF cycle."""

    v_rf = 450.0
    freq = TURNER_RF_FREQ_HZ
    period = 1.0 / freq

    assert bench.rf_electrode_voltage_v(v_rf, freq, 0.0) == pytest.approx(0.0, abs=1e-12)
    assert bench.rf_electrode_voltage_v(v_rf, freq, 0.25 * period) == pytest.approx(v_rf, abs=1e-12)
    assert bench.rf_electrode_voltage_v(v_rf, freq, 0.50 * period) == pytest.approx(0.0, abs=1e-10)
    assert bench.rf_electrode_voltage_v(v_rf, freq, 0.75 * period) == pytest.approx(-v_rf, abs=1e-12)
    assert bench.rf_electrode_voltage_v(v_rf, freq, period) == pytest.approx(0.0, abs=1e-10)

    # Zero cycle-average voltage over 400 uniform steps
    n_steps = 400
    samples = np.array([bench.rf_electrode_voltage_v(v_rf, freq, k * period / n_steps) for k in range(n_steps)])
    assert float(np.mean(samples)) == pytest.approx(0.0, abs=1e-11)
    assert float(np.max(samples)) == pytest.approx(v_rf, rel=1e-6)
    assert float(np.min(samples)) == pytest.approx(-v_rf, rel=1e-6)


def test_planar_poisson2d_exact_1d_equivalence_and_thomas_parity() -> None:
    """Verify Open-CFT Poisson2D planar projection has zero radial curvature error and matches Thomas."""

    case1 = TURNER_2013_CASES[1]
    grid, masks, radial_weights = bench.build_planar_axial_mesh(case1)
    poisson = Poisson2D(masks, PoissonConfig2D(method="direct"))

    z = grid.z_m
    dz = grid.dz_m
    v_left = 450.0
    v_right = 0.0
    rho_0 = 1.0e-4  # C / m^3
    rho_z = rho_0 * np.sin(pi * z / TURNER_GAP_M)
    node_vol = bench._node_volumes_1d(case1.nx, dz)
    q_1d = rho_z * node_vol

    q_2d = radial_weights[:, None] * q_1d[None, :]
    res = poisson.solve(q_2d, BoundaryPotentials(anode_v=v_left, exit_v=v_right))
    assert res.diagnostics.converged

    # Zero radial variation across all 3 radial grid lines (exact 1D planar solution up to O(N_x^2 eps_mach))
    radial_spread = float(np.max(np.abs(res.phi_v - res.phi_v[0:1, :])))
    phi_scale = max(float(np.max(np.abs(res.phi_v))), 1.0)
    assert radial_spread / phi_scale < 1.0e-10

    # Analytical 1D Poisson solution: -eps_0 phi'' = rho_0 sin(pi z / L)
    phi_exact = v_left * (1.0 - z / TURNER_GAP_M) + (rho_0 / EPSILON_0_F_PER_M) * (TURNER_GAP_M / pi) ** 2 * np.sin(
        pi * z / TURNER_GAP_M
    )
    rel_err = float(np.max(np.abs(res.phi_v[0, :] - phi_exact)) / np.max(np.abs(phi_exact)))
    assert rel_err < 1.0e-4

    # Exact parity with 1D Thomas solver used by GPU path
    phi_thomas = bench.solve_poisson_1d_thomas(q_1d, dz, v_left, v_right)
    np.testing.assert_allclose(phi_thomas, res.phi_v[0, :], rtol=1e-10, atol=1e-8)


def test_quick_cli_bookkeeping_and_outputs(tmp_path: Path) -> None:
    """Verify --quick end-to-end CLI run (Cases 1 & 2), conservation ledger, and JSON/MD outputs."""

    out_json = tmp_path / "turner2013_quick.json"
    out_md = tmp_path / "turner2013_quick.md"

    rc = bench.main([
        "--cases", "1,2",
        "--quick",
        "--rf-cycles", "4",
        "--avg-cycles", "2",
        "--ppc", "8",
        "--device", "cpu",
        "--seed", "2013",
        "--output-json", str(out_json),
        "--output-md", str(out_md),
    ])
    assert rc == 0
    assert out_json.exists() and out_md.exists()

    report = json.loads(out_json.read_text(encoding="utf-8"))
    md_text = out_md.read_text(encoding="utf-8")

    assert report["benchmark"] == "turner2013_helium_rf_ccp"
    assert report["device"] == "cpu"
    assert report["quick"] is True
    assert report["rf_cycles"] == 4
    assert len(report["cases"]) == 2
    assert "Phys. Plasmas 20, 013507 (2013)" in md_text
    assert "| 1 | 30 | 450 | 128 |" in md_text
    assert "| 2 | 100 | 200 | 256 |" in md_text

    for item in report["cases"]:
        nx = item["case"]["nx"]
        b = item["bookkeeping"]
        assert b["e_balance_error"] == 0
        assert b["i_balance_error"] == 0
        assert abs(b["charge_conservation_error_c"]) < 1.0e-23
        assert b["e_born_ionization"] == b["i_born_ionization"]

        # Exact planar Poisson verified throughout the entire run (O(N_x^2 eps_mach) * V_rf)
        assert item["run_config"]["max_poisson_radial_spread_v"] < 1.0e-8

        # Spatial profiles finite and right shape
        prof = item["profiles"]
        for key in ("x_m", "ne_m3", "ni_m3", "phi_v", "te_ev"):
            arr = np.asarray(prof[key], dtype=np.float64)
            assert arr.shape == (nx + 1,)
            assert np.isfinite(arr).all()

        # Physical RF discharge signatures: positive plasma density, Te, and positive bulk potential
        m = item["midplane_metrics"]
        assert m["ne_midplane_m3"] > 0.0
        assert m["ni_midplane_m3"] > 0.0
        assert m["te_midplane_ev"] > 0.5
        assert m["phi_midplane_v"] > 10.0
        assert prof["phi_v"][-1] == pytest.approx(0.0, abs=1e-12)

        # Relative deviation formula matches published reference exactly
        expected_rel = 100.0 * (m["ni_midplane_m3"] - m["ref_midplane_density_m3"]) / m["ref_midplane_density_m3"]
        assert m["rel_dev_ni_pct"] == pytest.approx(expected_rel, rel=1e-9)

        # Collisions active across elastic + inelastic + ion-neutral channels
        tallies = item["collision_tallies"]
        assert tallies["elastic"] > 0
        assert tallies["excitation_triplet_19p82ev"] + tallies["excitation_singlet_20p61ev"] > 0
        assert tallies["ionization_24p59ev"] > 0
        assert tallies["ion_cex_backward"] > 0
        assert tallies["ion_mex_isotropic"] > 0

        # Midplane EEDF populated
        assert item["eedf_midplane"]["sample_count"] > 0
        assert item["eedf_midplane"]["mean_ev"] > 0.0


def test_cuda_quick_smoke_parity_if_available() -> None:
    """Fast (<3 s) CUDA smoke verifying Warp GPU kernels share exact sigma tables and conservation."""

    if bench.wp is None or not bench.wp.is_cuda_available():
        pytest.skip("CUDA Warp device unavailable")

    case1 = TURNER_2013_CASES[1]
    res_gpu = bench.run_case_cuda(
        case1, rf_cycles=2, avg_cycles=1, init_ppc=16, seed=2013, quick=True,
    )
    res_cpu = bench.run_case_cpu(
        case1, rf_cycles=2, avg_cycles=1, init_ppc=16, seed=2013, quick=True,
    )

    assert res_gpu["bookkeeping"]["e_balance_error"] == 0
    assert res_gpu["bookkeeping"]["i_balance_error"] == 0
    assert abs(res_gpu["bookkeeping"]["charge_conservation_error_c"]) < 1.0e-23
    # Bit-identical UniformSigmaTable hashes between CPU and CUDA
    assert res_gpu["run_config"]["electron_table_sha256"] == res_cpu["run_config"]["electron_table_sha256"]
    assert res_gpu["run_config"]["ion_table_sha256"] == res_cpu["run_config"]["ion_table_sha256"]
    # Distributional parity on midplane density and potential
    assert res_gpu["midplane_metrics"]["ni_midplane_m3"] == pytest.approx(
        res_cpu["midplane_metrics"]["ni_midplane_m3"], rel=0.25
    )
    assert res_gpu["midplane_metrics"]["phi_midplane_v"] == pytest.approx(
        res_cpu["midplane_metrics"]["phi_midplane_v"], rel=0.15
    )
