"""Comprehensive CPU + CUDA test suite for Benchmark G1:
NSTAR (30 cm, Deep Space 1) Gridded Ion Thruster Single-Aperture 2D-rz Ion Optics
+ CEX Accelerator-Grid Sputtering Benchmark.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from cft_revival.pic2d.git_ion_optics import (
    ELECTRODE_ACCEL,
    ELECTRODE_OPEN,
    ELECTRODE_SCREEN,
    MO_SPUTTER_THRESHOLD_EV,
    NSTAROpticsConfig,
    NSTAROpticsSolver,
    build_clausing_neutral_density,
    build_nstar_electrode_mask,
    cex_cross_section_m2,
    child_langmuir_reference,
    mo_sputter_yield,
)
from cft_revival.pic2d.models import PIC2DValidationError

try:
    import warp as wp

    wp.init()
    CUDA_AVAILABLE = bool(wp.is_cuda_available())
except (ImportError, RuntimeError, ValueError):
    CUDA_AVAILABLE = False

_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))


# --------------------------------------------------------------------------- Geometry & Validation


def test_nstar_th15_geometry_and_electrode_masks() -> None:
    """Verify exact NSTAR TH15 single-aperture dimensions, masks, and Dirichlet potentials."""
    cfg = NSTAROpticsConfig(nr=48, nz=322, device="cpu")
    assert cfg.r_max_m == pytest.approx(1.11e-3)
    assert cfg.z_screen_start_m == pytest.approx(1.50e-3)
    assert cfg.z_screen_end_m == pytest.approx(1.88e-3)
    assert cfg.r_screen_m == pytest.approx(0.955e-3)
    assert cfg.z_accel_start_m == pytest.approx(2.54e-3)
    assert cfg.z_accel_end_m == pytest.approx(3.05e-3)
    assert cfg.r_accel_m == pytest.approx(0.57e-3)
    assert cfg.z_max_m == pytest.approx(8.05e-3)
    assert cfg.v_plasma_v == pytest.approx(1125.0)
    assert cfg.v_screen_v == pytest.approx(1100.0)
    assert cfg.v_accel_v == pytest.approx(-180.0)
    assert cfg.v_exit_v == pytest.approx(0.0)

    r_m, z_m, emask, dmask, dphi = build_nstar_electrode_mask(cfg)
    assert r_m.shape == (cfg.nr + 1,)
    assert z_m.shape == (cfg.nz + 1,)
    assert emask.shape == (cfg.nr + 1, cfg.nz + 1)
    assert np.all(emask[:, 0] == ELECTRODE_OPEN)
    assert np.all(emask[:, -1] == ELECTRODE_OPEN)
    assert np.all(emask[0, :] == ELECTRODE_OPEN)  # Axis r=0 is completely open

    # Screen metal occupies r >= 0.955 mm, z in [1.50, 1.88] mm at +1100 V
    screen_nodes = emask == ELECTRODE_SCREEN
    assert np.any(screen_nodes)
    assert np.all(dmask[screen_nodes])
    assert np.allclose(dphi[screen_nodes], 1100.0)
    rr, zz = np.meshgrid(r_m, z_m, indexing="ij")
    assert np.all(rr[screen_nodes] >= cfg.r_screen_m - 1.0e-12)
    assert np.all(zz[screen_nodes] >= cfg.z_screen_start_m - 1.0e-12)
    assert np.all(zz[screen_nodes] <= cfg.z_screen_end_m + 1.0e-12)

    # Accel metal occupies r >= 0.57 mm, z in [2.54, 3.05] mm at -180 V
    accel_nodes = emask == ELECTRODE_ACCEL
    assert np.any(accel_nodes)
    assert np.all(dmask[accel_nodes])
    assert np.allclose(dphi[accel_nodes], -180.0)
    assert np.all(rr[accel_nodes] >= cfg.r_accel_m - 1.0e-12)
    assert np.all(zz[accel_nodes] >= cfg.z_accel_start_m - 1.0e-12)
    assert np.all(zz[accel_nodes] <= cfg.z_accel_end_m + 1.0e-12)

    # Upstream/downstream boundaries
    assert np.all(dmask[:, 0])
    assert np.allclose(dphi[:, 0], 1125.0)
    assert np.all(dmask[:, -1])
    assert np.allclose(dphi[:, -1], 0.0)


def test_config_validation_rejects_bad_inputs() -> None:
    with pytest.raises(PIC2DValidationError):
        NSTAROpticsConfig(r_accel_m=1.2e-3)  # exceeds r_max_m = 1.11 mm
    with pytest.raises(PIC2DValidationError):
        NSTAROpticsConfig(n0_m3=-1.0e17)
    with pytest.raises(PIC2DValidationError):
        NSTAROpticsConfig(poisson_tol=1.0e-9, poisson_contract_tol=1.0e-11)
    with pytest.raises(PIC2DValidationError):
        NSTAROpticsConfig(nr=4)


# --------------------------------------------------------------------------- Physics Micro-Models


def test_cex_cross_section_and_mo_sputtering_physics() -> None:
    # Miller et al. (2002) resonant Xe+ - Xe CEX cross section
    s1 = float(cex_cross_section_m2(1.0))
    s100 = float(cex_cross_section_m2(100.0))
    s1000 = float(cex_cross_section_m2(1000.0))
    assert s1 == pytest.approx(8.73e-19, rel=1.0e-3)
    assert s100 == pytest.approx(6.01e-19, rel=1.0e-3)
    assert s1000 == pytest.approx(4.65e-19, rel=1.0e-3)
    assert s1 > s100 > s1000 > 0.0

    # Eckstein-Preuss / Yamamura Xe+ -> Mo sputtering (E_th = 27 eV)
    assert mo_sputter_yield(MO_SPUTTER_THRESHOLD_EV, 1.0) == 0.0
    assert mo_sputter_yield(20.0, 1.0) == 0.0
    assert mo_sputter_yield(200.0, 0.0) == 0.0  # Grazing cutoff
    y180 = mo_sputter_yield(180.0, 1.0)
    y300 = mo_sputter_yield(300.0, 1.0)
    y1000 = mo_sputter_yield(1000.0, 1.0)
    assert 0.20 < y180 < 0.36
    assert 0.45 < y300 < 0.65
    assert 1.20 < y1000 < 1.60
    # Yamamura angular enhancement peaks around ~65 deg vs normal incidence
    y180_oblique = mo_sputter_yield(180.0, np.cos(np.radians(65.0)))
    assert y180_oblique > 1.5 * y180


def test_clausing_neutral_density_and_child_langmuir_reference() -> None:
    cfg = NSTAROpticsConfig(nr=36, nz=200, device="cpu")
    r_m, z_m, emask, _, _ = build_nstar_electrode_mask(cfg)
    nn = build_clausing_neutral_density(cfg, r_m, z_m, emask)
    assert nn.shape == (cfg.nr + 1, cfg.nz + 1)
    assert np.all(np.isfinite(nn))
    assert np.all(nn >= 0.0)
    # Zero inside solid metal electrodes
    assert np.all(nn[emask != ELECTRODE_OPEN] == 0.0)
    # Monotonic drop along axis from discharge chamber through gap/accel to far plume
    axis_nn = nn[0, :]
    assert axis_nn[0] == pytest.approx(cfg.n_neutral_upstream_m3)
    j_gap = int(np.argmin(np.abs(z_m - 2.2e-3)))
    j_exit = cfg.nz
    assert axis_nn[0] > axis_nn[j_gap] > axis_nn[j_exit] > 0.0

    cl = child_langmuir_reference(cfg)
    assert 0.25 < cl["i_cl_ma"] < 0.40
    assert 40.0 < cl["ideal_v_beam_km_s"] < 41.5
    assert cl["goebel_katz_backstreaming_limit_v"] < 0.0


# --------------------------------------------------------------------------- Poisson + CPU/CUDA Parity


def test_poisson_solver_residual_and_negative_saddle_cpu() -> None:
    """Nonlinear Poisson-Boltzmann solver achieves FP64 residual < 1e-11 & phi_saddle < 0."""
    cfg = NSTAROpticsConfig(nr=32, nz=160, inject_per_step=12, device="cpu")
    solver = NSTAROpticsSolver(cfg)
    assert solver.last_poisson_rel_res < 1.0e-11
    assert solver.compute_poisson_residual() < 1.0e-11

    snap = solver.extract_snapshot()
    # Exact Dirichlet boundaries
    assert np.allclose(snap.phi_v[:, 0], cfg.v_plasma_v, atol=1.0e-12)
    assert np.allclose(snap.phi_v[:, -1], cfg.v_exit_v, atol=1.0e-12)
    assert np.allclose(snap.phi_v[snap.electrode_mask == ELECTRODE_SCREEN], cfg.v_screen_v)
    assert np.allclose(snap.phi_v[snap.electrode_mask == ELECTRODE_ACCEL], cfg.v_accel_v)

    # Exact radial Neumann symmetry E_r = 0 at r = 0 and r = R_max
    assert np.allclose(snap.e_r_vm[0, :], 0.0, atol=1.0e-12)
    assert np.allclose(snap.e_r_vm[-1, :], 0.0, atol=1.0e-12)

    # Strictly negative saddle-point potential blocking electron backstreaming
    sad = solver._compute_saddle_and_meniscus(snap.phi_v)
    assert sad["phi_saddle_v"] < -20.0
    assert sad["backstreaming_margin_v"] > 20.0

    # Raising V_accel toward 0 V shrinks the electron backstreaming margin
    cfg_weak = NSTAROpticsConfig(nr=32, nz=160, inject_per_step=12, v_accel_v=-120.0, device="cpu")
    solver_weak = NSTAROpticsSolver(cfg_weak)
    sad_weak = solver_weak._compute_saddle_and_meniscus(solver_weak.extract_snapshot().phi_v)
    assert sad_weak["phi_saddle_v"] > sad["phi_saddle_v"]


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")
def test_poisson_and_step_cpu_cuda_parity() -> None:
    """CPU and CUDA produce matching FP64 nonlinear Poisson solutions (< 1e-11) and trajectories."""
    cfg_cpu = NSTAROpticsConfig(nr=24, nz=120, inject_per_step=12, seed=42, device="cpu")
    cfg_gpu = NSTAROpticsConfig(
        nr=24, nz=120, inject_per_step=12, seed=42, use_cuda_graph=True, device="cuda"
    )
    s_cpu = NSTAROpticsSolver(cfg_cpu)
    s_gpu = NSTAROpticsSolver(cfg_gpu)

    assert s_cpu.last_poisson_rel_res < 1.0e-11
    assert s_gpu.last_poisson_rel_res < 1.0e-11

    phi_cpu = s_cpu.d_phi.numpy()
    phi_gpu = s_gpu.d_phi.numpy()
    max_diff_v = float(np.max(np.abs(phi_cpu - phi_gpu)))
    assert max_diff_v < 1.0e-9

    # Advance 40 steps on both and verify parity + CUDA Graph capture
    s_cpu.step(40, verify_residual=True)
    s_gpu.step(40, verify_residual=True)
    assert s_cpu.last_poisson_rel_res < 1.0e-11
    assert s_gpu.last_poisson_rel_res < 1.0e-11
    assert s_gpu._graph_captures == 1

    phi_diff_after = float(np.max(np.abs(s_cpu.d_phi.numpy() - s_gpu.d_phi.numpy())))
    # Small statistical RNG atomic-slot ordering difference in parallel injection is bounded
    assert phi_diff_after < 5.0


# --------------------------------------------------------------------------- Beamlet + Meniscus + CEX + Sputter


def test_meniscus_beamlet_acceleration_and_cex_sputtering() -> None:
    """Verify curved meniscus, ~40 km/s Xe+ beamlet, zero direct impingement, CEX & Mo sputtering."""
    dev = "cuda" if CUDA_AVAILABLE else "cpu"
    steps = 4500 if CUDA_AVAILABLE else 1600
    cfg = NSTAROpticsConfig(
        nr=32,
        nz=160,
        inject_per_step=16,
        n0_m3=2.0e17,
        n_neutral_upstream_m3=2.5e18,
        enable_cex=True,
        seed=1999,
        device=dev,
    )
    solver = NSTAROpticsSolver(cfg)
    res = solver.run(steps, diag_interval=400, avg_start_step=int(0.55 * steps))
    s = res.summary
    snap = res.snapshot_2d

    # Poisson residual strictly below 1e-11 throughout the run
    assert s["poisson_rel_residual_max"] < 1.0e-11
    assert s["poisson_rel_residual_final"] < 1.0e-11

    # Negative saddle-point potential blocking electron backstreaming
    assert s["phi_saddle_v"] < -20.0
    assert s["backstreaming_margin_v"] > 20.0

    # Curved upstream plasma meniscus forms upstream of the 1.50 mm screen grid
    assert 0.5 < s["meniscus_z_axis_mm"] < 1.55
    assert s["meniscus_curvature_mm"] > 0.0

    # Clean high-voltage Xe+ beamlet acceleration (~40.66 km/s = sqrt(2*e*1125/m_Xe))
    assert 38.0 < s["exit_v_iz_km_s"] < 42.5
    assert 0.10 < s["i_beam_ma"] < 0.28
    assert s["direct_impingement_pct"] < 0.1
    assert 2.0 < s["theta_95_deg"] < 20.0

    # CEX slow-ion generation & Mo sputtering on the -180 V accel grid
    assert s["cex_events_optics_plume_macro"] > 0.0
    assert float(np.max(snap.n_i_cex_m3)) > 0.0
    assert s["i_accel_cex_ua"] > 0.0
    assert s["accel_impingement_fraction"] > 0.0
    assert (s["accel_barrel_erosion_mm_per_khr"] + s["accel_downstream_erosion_mm_per_khr"]) > 0.0
    assert float(np.max(snap.sputter_flux_mo)) > 0.0

    if CUDA_AVAILABLE:
        assert res.graph_captures >= 1


def test_cex_disabled_produces_zero_cex_population_and_impingement() -> None:
    """Disabling CEX yields identically zero CEX ion density and zero CEX accel current."""
    dev = "cuda" if CUDA_AVAILABLE else "cpu"
    cfg = NSTAROpticsConfig(
        nr=24,
        nz=120,
        inject_per_step=12,
        enable_cex=False,
        device=dev,
    )
    solver = NSTAROpticsSolver(cfg)
    res = solver.run(600, diag_interval=300, avg_start_step=300)
    assert res.summary["cex_events_optics_plume_macro"] == 0.0
    assert res.summary["i_accel_cex_ua"] == 0.0
    assert float(np.max(res.snapshot_2d.n_i_cex_m3)) == 0.0
    assert res.summary["poisson_rel_residual_max"] < 1.0e-11


# --------------------------------------------------------------------------- CLI Export Test


def test_cli_json_md_and_snapshot_export(tmp_path: Path) -> None:
    """Verify bench_paper_git_optics CLI writes valid JSON, Markdown, and NPZ snapshot."""
    import bench_paper_git_optics as cli

    out_json = tmp_path / "git_optics.json"
    out_md = tmp_path / "git_optics.md"
    out_npz = tmp_path / "git_optics.npz"

    dev = "cuda" if CUDA_AVAILABLE else "cpu"
    rc = cli.main(
        [
            "--device",
            dev,
            "--nr",
            "24",
            "--nz",
            "120",
            "--steps",
            "300",
            "--inject-per-step",
            "12",
            "--n0",
            "2.2e17",
            "--v-screen",
            "1100",
            "--v-accel",
            "-180",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
            "--output-snapshot",
            str(out_npz),
            "--quiet",
        ]
    )
    assert rc == 0
    assert out_json.exists()
    assert out_md.exists()
    assert out_npz.exists()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["schema"] == cli.SCHEMA_VERSION
    assert payload["summary"]["poisson_rel_residual_max"] < 1.0e-11
    assert payload["summary"]["phi_saddle_v"] < 0.0
    assert "reference_comparison" in payload

    md = out_md.read_text(encoding="utf-8")
    assert "NSTAR (30 cm, Deep Space 1)" in md
    assert "phi_saddle" in md
    assert "Mo Barrel Radial Erosion Rate" in md

    with np.load(out_npz, allow_pickle=True) as z:
        required_2d = (
            "phi_v",
            "e_r_vm",
            "e_z_vm",
            "n_i_fast_m3",
            "n_i_cex_m3",
            "v_iz_kms",
            "n_neutral_m3",
            "electrode_mask",
            "sputter_flux_mo",
        )
        assert z["r_mm"].shape == (25,)
        assert z["z_mm"].shape == (121,)
        for key in required_2d:
            assert key in z.files, f"missing snapshot key {key}"
            arr = z[key]
            assert arr.shape == (25, 121)
            assert np.all(np.isfinite(arr))
        assert set(np.unique(z["electrode_mask"]).tolist()).issubset({0, 1, 2})
        assert 1 in z["electrode_mask"]
        assert 2 in z["electrode_mask"]
