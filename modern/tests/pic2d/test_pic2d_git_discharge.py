"""Comprehensive verification suite for Benchmark G2: NSTAR 30 cm Ring-Cusp GIT (CPU + CUDA).

Covers:
  1. Exact C^infinity divergence-free 3-ring-cusp magnetic field: Stokes div(B) flux
     residual < 1e-14, 2nd-order FD div(B) convergence, B_r(0, z) == 0, 3 alternating-polarity
     Sm2Co17 wall cusps in 150-200 mT, and nearly field-free interior magnetic bucket (< 5 mT).
  2. Cylindrical 2D-rz semi-implicit ECsim MG-PCG Poisson solver: FP64 relative residual
     < 1e-11 for both vacuum Laplace/Poisson (2nd-order convergence vs exact analytical
     solution) and strongly varying anisotropic chi(r, z), plus strict CPU/CUDA parity.
  3. Exact int64 fixed-point Verboncoeur charge conservation (0 ULPs across e-, Xe+, Xe2+)
     and unbiased uniform nodal density at r = 0.
  4. Primary electron trapping & mirror confinement in the 3-ring-cusp magnetic bucket
     compared against an unmagnetized B = 0 control.
  5. Self-consistent Biagi-v7.1 Xe MCC + Rejoub direct & Achenbach stepwise Xe2+ generation
     from zero initial Xe2+ seed, with exact charge conservation across in-place Xe+ -> Xe2+
     promotion and self-consistent 2D neutral xenon evolution.
  6. End-to-end CPU and CUDA simulation runs (positive beam flatness, discharge metrics,
     hybrid Larmor leak width, CUDA Graph capture) and CLI JSON/MD/NPZ export validation.
"""

from __future__ import annotations

import json
import sys
from math import isfinite, pi, sqrt
from pathlib import Path

import numpy as np
import pytest

from cft_revival.pic2d.git_discharge import (
    DEFAULT_NSTAR_SPEC,
    NSTAR_TH15_REF,
    CylindricalMGPoissonSolver,
    GITDischargeConfig,
    GITDischargeSolver,
    NSTARSpec,
    build_git_xenon_sigma_table,
    nstar_magnetic_flux_and_field,
    verify_ring_cusp_field,
)
from cft_revival.pic2d.models import (
    ELECTRON_MASS_KG,
    EPSILON_0_F_PER_M,
    EV_J,
    PIC2DValidationError,
)


def _warp_cuda_available() -> bool:
    try:
        import warp as wp

        wp.init()
        return bool(wp.is_cuda_available())
    except (ImportError, RuntimeError, OSError):
        return False


def _warp_device(name: str):
    import warp as wp

    wp.init()
    return wp.get_device(name)


# =============================================================================
# 1. Exact C^infinity Divergence-Free 3-Ring-Cusp Magnetic Field & Bucket
# =============================================================================


def test_ring_cusp_magnetic_field_div_free_cusps_and_bucket() -> None:
    spec = DEFAULT_NSTAR_SPEC
    r = np.linspace(0.0, spec.chamber_radius_m, 61)
    z = np.linspace(0.0, spec.chamber_length_m, 65)
    rr, zz = np.meshgrid(r, z, indexing="ij")

    psi, b_r, b_z = nstar_magnetic_flux_and_field(rr, zz, spec)
    report = verify_ring_cusp_field(r, z, psi, b_r, b_z, spec)

    assert report["max_stokes_flux_rel"] < 1.0e-14
    assert report["axis_max_br_t"] == 0.0
    assert report["alternating_polarities"] is True

    # Strong localized wall cusps: 150-200 mT at all 3 rings
    for key in ("backplate_cusp_b_t", "mid_wall_cusp_b_t", "front_wall_cusp_b_t"):
        b_mt = report[key] * 1.0e3
        assert 150.0 <= b_mt <= 200.0, f"{key} = {b_mt:.1f} mT outside [150, 200] mT"

    # Nearly field-free interior magnetic bucket: |B| < 5 mT on axis & low interior mean
    assert report["axis_max_b_t"] * 1.0e3 < 5.0
    assert report["bucket_mean_b_t"] * 1.0e3 < 3.0


def test_ring_cusp_magnetic_field_second_order_fd_div_convergence() -> None:
    spec = DEFAULT_NSTAR_SPEC
    errs_global = []
    errs_interior = []
    # Asymptotic regime dr <= magnet standoff (2.5 -> 1.25 -> 0.625 mm vs d = 3.0 mm)
    for n in (60, 120, 240):
        r = np.linspace(0.0, spec.chamber_radius_m, n + 1)
        z = np.linspace(0.0, spec.chamber_length_m, n + 1)
        rr, zz = np.meshgrid(r, z, indexing="ij")
        psi, b_r, b_z = nstar_magnetic_flux_and_field(rr, zz, spec)
        rep = verify_ring_cusp_field(r, z, psi, b_r, b_z, spec)
        assert rep["max_stokes_flux_rel"] < 1.0e-14
        errs_global.append(rep["max_fd_div_b_t_per_m"])

        # Fixed interior subdomain (r <= 0.85 R_ch, z >= 0.10 L_ch) avoids moving-wall-cell shift
        dr = float(r[1] - r[0])
        dz = float(z[1] - z[0])
        r_br = r[:, None] * b_r
        r_mid = 0.5 * (r[:-1] + r[1:])[:, None]
        div_fd = (
            0.5 * ((r_br[1:, :-1] + r_br[1:, 1:]) - (r_br[:-1, :-1] + r_br[:-1, 1:])) / (dr * r_mid)
            + 0.5 * ((b_z[:-1, 1:] + b_z[1:, 1:]) - (b_z[:-1, :-1] + b_z[1:, :-1])) / dz
        )
        i_end = int(0.85 * n)
        j_start = int(0.10 * n)
        errs_interior.append(float(np.max(np.abs(div_fd[:i_end, j_start:]))))

    # Global max converges cleanly (~3x accounting for outermost cell approaching wall magnets)
    assert errs_global[1] < errs_global[0] / 2.5
    assert errs_global[2] < errs_global[1] / 2.8
    # Interior subdomain converges at 2nd order (approaching 4.0x as h -> 0)
    assert errs_interior[0] / errs_interior[1] > 3.2
    assert errs_interior[1] / errs_interior[2] > 3.6


def test_validation_guards_fail_closed() -> None:
    with pytest.raises(PIC2DValidationError):
        NSTARSpec(chamber_radius_m=-0.1)
    with pytest.raises(PIC2DValidationError):
        NSTARSpec(screen_transparency=1.2)
    with pytest.raises(PIC2DValidationError):
        GITDischargeConfig(nr=4, nz=16)
    with pytest.raises(PIC2DValidationError):
        GITDischargeConfig(ecsim_theta=0.0)


# =============================================================================
# 2. Cylindrical 2D-rz Semi-Implicit MG-PCG Poisson Solver & CPU/CUDA Parity
# =============================================================================


def _make_nstar_poisson_problem(nr: int, nz: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    spec = DEFAULT_NSTAR_SPEC
    r = np.linspace(0.0, spec.chamber_radius_m, nr + 1)
    z = np.linspace(0.0, spec.chamber_length_m, nz + 1)
    rr, zz = np.meshgrid(r, z, indexing="ij")

    unk = np.ones((nr + 1, nz + 1), dtype=np.int32)
    unk[nr, :] = 0
    unk[:, 0] = 0
    unk[:, nz] = 0

    phi_bc = np.zeros((nr + 1, nz + 1), dtype=np.float64)
    phi_bc[nr, :nz] = spec.anode_voltage_v
    cath = r < spec.cathode_radius_m - 1.0e-12
    phi_bc[cath, 0] = spec.cathode_voltage_v
    phi_bc[~cath, 0] = spec.anode_voltage_v
    phi_bc[:, nz] = spec.screen_voltage_v

    # Strongly varying anisotropic ECsim susceptibility chi_r != chi_z in [0.2, 75]
    chi_r = 0.2 + 50.0 * np.exp(-((rr / spec.chamber_radius_m) ** 2) - ((zz - 0.5 * spec.chamber_length_m) / (0.35 * spec.chamber_length_m)) ** 2)
    chi_z = 0.3 + 75.0 * np.exp(-((rr / spec.chamber_radius_m) ** 2) - ((zz - 0.55 * spec.chamber_length_m) / (0.40 * spec.chamber_length_m)) ** 2)

    rng = np.random.default_rng(12345)
    q_node = rng.normal(0.0, 2.0e-11, size=(nr + 1, nz + 1))
    return unk, phi_bc, q_node, chi_r, chi_z


def test_cylindrical_poisson_analytical_convergence_and_residual() -> None:
    """Verify exact analytical cylindrical solution converges at 2nd order and residual < 1e-11."""
    r_max = DEFAULT_NSTAR_SPEC.chamber_radius_m
    z_max = DEFAULT_NSTAR_SPEC.chamber_length_m
    dev = _warp_device("cpu")

    l2_errs = []
    for n in (16, 32, 64):
        r = np.linspace(0.0, r_max, n + 1)
        z = np.linspace(0.0, z_max, n + 1)
        rr, zz = np.meshgrid(r, z, indexing="ij")

        # Exact solution: phi(r, z) = 25 * (1 - (r/R)^2) * sin(pi * z / L)
        # Satisfies dphi/dr(0, z) = 0 and phi = 0 on r = R, z = 0, z = L
        phi_exact = 25.0 * (1.0 - (rr / r_max) ** 2) * np.sin(pi * zz / z_max)
        # -div(eps0 grad phi) = eps0 * 25 * sin(pi z/L) * [4/R^2 + (pi/L)^2 (1 - (r/R)^2)]
        rho = EPSILON_0_F_PER_M * 25.0 * np.sin(pi * zz / z_max) * (
            4.0 / (r_max**2) + ((pi / z_max) ** 2) * (1.0 - (rr / r_max) ** 2)
        )

        unk = np.ones((n + 1, n + 1), dtype=np.int32)
        unk[n, :] = 0
        unk[:, 0] = 0
        unk[:, n] = 0
        phi_bc = np.zeros((n + 1, n + 1), dtype=np.float64)

        solver = CylindricalMGPoissonSolver(n, n, r_max, z_max, unk, phi_bc, dev)
        q_node = rho * solver.node_vol_np
        phi_num, rel_res = solver.solve_numpy(q_node, n_iters=16, cold_start=True)

        assert rel_res < 1.0e-11, f"n={n}: rel_res={rel_res:.3e}"
        err = float(np.sqrt(np.mean((phi_num - phi_exact) ** 2)))
        l2_errs.append(err)

    # 2nd-order convergence: halving h reduces error by ~4x
    assert l2_errs[0] / l2_errs[1] > 3.7
    assert l2_errs[1] / l2_errs[2] > 3.8


def test_cylindrical_poisson_variable_anisotropic_chi_residual_and_cuda_parity() -> None:
    """Verify FP64 residual < 1e-11 with strong anisotropic chi(r,z) and exact CPU/CUDA parity."""
    nr, nz = 30, 32
    spec = DEFAULT_NSTAR_SPEC
    unk, phi_bc, q_node, chi_r, chi_z = _make_nstar_poisson_problem(nr, nz)

    cpu_solver = CylindricalMGPoissonSolver(
        nr, nz, spec.chamber_radius_m, spec.chamber_length_m, unk, phi_bc, _warp_device("cpu")
    )
    phi_cpu, res_cpu = cpu_solver.solve_numpy(q_node, chi_r_node=chi_r, chi_z_node=chi_z, n_iters=24)
    assert res_cpu < 1.0e-11, f"CPU Poisson residual too high: {res_cpu:.3e}"
    assert np.all(np.isfinite(phi_cpu))

    if _warp_cuda_available():
        gpu_solver = CylindricalMGPoissonSolver(
            nr, nz, spec.chamber_radius_m, spec.chamber_length_m, unk, phi_bc, _warp_device("cuda:0")
        )
        phi_gpu, res_gpu = gpu_solver.solve_numpy(q_node, chi_r_node=chi_r, chi_z_node=chi_z, n_iters=24)
        assert res_gpu < 1.0e-11, f"CUDA Poisson residual too high: {res_gpu:.3e}"
        max_diff = float(np.max(np.abs(phi_cpu - phi_gpu)))
        assert max_diff < 1.0e-10, f"CPU/CUDA Poisson mismatch: {max_diff:.3e} V"


# =============================================================================
# 3. Exact int64 Fixed-Point Charge Conservation & Unbiased r = 0 Deposit
# =============================================================================


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_exact_int64_charge_conservation(device: str) -> None:
    if device == "cuda" and not _warp_cuda_available():
        pytest.skip("CUDA unavailable")

    cfg = GITDischargeConfig(
        nr=16,
        nz=16,
        dt_s=40.0e-12,
        target_pairs=2_000,
        initial_xe2_fraction=0.10,
        use_cuda_graph=(device == "cuda"),
        seed=42,
        device=device,
    )
    solver = GITDischargeSolver(cfg)
    chk0 = solver.check_charge_conservation()
    assert chk0["exact_integer_conservation"] is True
    assert chk0["err_e_fp_ulps"] == 0
    assert chk0["err_xe1_fp_ulps"] == 0
    assert chk0["err_xe2_fp_ulps"] == 0
    assert chk0["err_net_q_fp_ulps"] == 0

    solver.step(15)
    chk1 = solver.check_charge_conservation()
    assert chk1["exact_integer_conservation"] is True
    assert chk1["err_net_q_fp_ulps"] == 0


def test_verboncoeur_deposit_is_unbiased_on_axis() -> None:
    """Uniform particle density in r^2 must produce unbiased nodal density at r = 0."""
    import warp as wp

    n_p = 80_000
    cfg = GITDischargeConfig(nr=16, nz=16, target_pairs=n_p, capacity_factor=1.5, device="cpu", seed=7)
    solver = GITDischargeSolver(cfg)

    # Replace electrons with a dense uniform volumetric sample (n_p = 80,000)
    rng = np.random.default_rng(77)
    r_u = cfg.spec.chamber_radius_m * np.sqrt(rng.random(n_p))
    z_u = cfg.spec.chamber_length_m * rng.random(n_p)

    r_pad = np.full(solver.e_cap, -1.0, dtype=np.float64)
    z_pad = np.zeros(solver.e_cap, dtype=np.float64)
    r_pad[:n_p] = r_u
    z_pad[:n_p] = z_u
    wp.copy(solver.e_r, wp.array(r_pad, dtype=wp.float64, device=solver.device))
    wp.copy(solver.e_z, wp.array(z_pad, dtype=wp.float64, device=solver.device))
    cnt = solver.counters_dev.numpy().copy()
    cnt[0] = n_p
    wp.copy(solver.counters_dev, wp.array(cnt, dtype=wp.int32, device=solver.device))

    fields = solver.snapshot_fields()
    ne = fields["n_e_m3"]
    expected = (n_p * solver.macro_weight) / cfg.spec.chamber_volume_m3
    # Interior axial slice 2..-2: axis density (i=0) and bulk density (i=4..12) must both match expected
    axis_mean = float(np.mean(ne[0, 2:-2]))
    bulk_mean = float(np.mean(ne[4:12, 2:-2]))
    assert abs(bulk_mean - expected) / expected < 0.03
    assert abs(axis_mean - expected) / expected < 0.12


# =============================================================================
# 4. Primary Electron Trapping & Ring-Cusp Magnetic Confinement
# =============================================================================


def test_primary_electron_trapping_in_ring_cusps_vs_unmagnetized() -> None:
    """3-ring-cusp magnetic bucket strongly confines 25 eV primaries vs B = 0 control."""
    import warp as wp

    def _run_primary_wall_loss(magnetic_scale: float) -> tuple[int, float]:
        spec = NSTARSpec(magnetic_scale=magnetic_scale, discharge_current_a=0.01)
        cfg = GITDischargeConfig(
            nr=24,
            nz=24,
            dt_s=25.0e-12,
            target_pairs=2_000,
            initial_primary_fraction=1.0,
            enable_mcc=False,
            enable_self_consistent_neutrals=False,
            use_cuda_graph=False,
            seed=99,
            device="cpu",
            spec=spec,
        )
        solver = GITDischargeSolver(cfg)
        # Place 25 eV primary electrons in the outer bucket approaching the cylindrical wall
        rng = np.random.default_rng(123)
        n_p = 2_000
        r_p = spec.chamber_radius_m * np.sqrt(0.45 + 0.40 * rng.random(n_p))
        z_p = spec.chamber_length_m * (0.10 + 0.85 * rng.random(n_p))
        v_p = sqrt(2.0 * spec.primary_energy_ev * EV_J / ELECTRON_MASS_KG)
        cos_th = 1.0 - 2.0 * rng.random(n_p)
        sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
        phi = 2.0 * pi * rng.random(n_p)

        def _pad(arr: np.ndarray, fill: float = 0.0, dt: object = np.float64) -> np.ndarray:
            out = np.full(solver.e_cap, fill, dtype=dt)
            out[: arr.size] = arr
            return out

        dev = solver.device
        wp.copy(solver.e_r, wp.array(_pad(r_p, -1.0), dtype=wp.float64, device=dev))
        wp.copy(solver.e_z, wp.array(_pad(z_p, 0.0), dtype=wp.float64, device=dev))
        wp.copy(solver.e_vr, wp.array(_pad(v_p * sin_th * np.cos(phi)), dtype=wp.float64, device=dev))
        wp.copy(solver.e_vt, wp.array(_pad(v_p * sin_th * np.sin(phi)), dtype=wp.float64, device=dev))
        wp.copy(solver.e_vz, wp.array(_pad(v_p * cos_th), dtype=wp.float64, device=dev))
        wp.copy(solver.e_prim, wp.array(_pad(np.ones(n_p, dtype=np.int32), 0, np.int32), dtype=wp.int32, device=dev))
        # Match ions at same positions so E-field stays small and isolates magnetic mirror trapping
        wp.copy(solver.i_r, wp.array(_pad(r_p, -1.0), dtype=wp.float64, device=dev))
        wp.copy(solver.i_z, wp.array(_pad(z_p, 0.0), dtype=wp.float64, device=dev))

        # Run 800 steps = 20 ns (ballistic radial crossing of outer 4 cm at 3e6 m/s is ~13 ns)
        res = solver.run(steps=800, diag_interval=400, avg_fraction=1.0)
        return int(res.summary["primary_wall_losses"]), float(res.summary["cusp_wall_localization_fraction"])

    lost_mag, cusp_loc_mag = _run_primary_wall_loss(1.0)
    lost_nomag, cusp_loc_nomag = _run_primary_wall_loss(0.0)

    # Ring-cusp magnetic mirrors must trap primary electrons (much fewer wall losses than B = 0)
    assert lost_nomag >= 80
    assert lost_mag < 0.55 * lost_nomag, f"Expected strong cusp trapping: mag={lost_mag} vs nomag={lost_nomag}"
    # Anode wall electron losses in magnetized ring-cusp must localize near the cusps vs uniform B = 0
    if lost_mag >= 10:
        assert cusp_loc_mag > cusp_loc_nomag, (
            f"Expected magnetized cusp localization ({cusp_loc_mag:.2f}) > unmagnetized ({cusp_loc_nomag:.2f})"
        )


# =============================================================================
# 5. Biagi-v7.1 Xe MCC + Direct & Stepwise Xe2+ Generation
# =============================================================================


def test_biagi_and_xe2_cross_section_table_integrity() -> None:
    sigma, thresholds, meta = build_git_xenon_sigma_table(energy_step_ev=0.1, energy_max_ev=200.0)
    assert sigma.shape[0] == 8
    assert thresholds.shape == (8,)
    assert np.all(np.isfinite(sigma))
    assert np.all(sigma >= 0.0)
    assert len(meta["biagi_payload_sha256"]) == 64
    assert len(meta["xe2_payload_sha256"]) == 64

    # Strict threshold cutoffs: 0 below threshold, positive above
    e_grid = np.arange(sigma.shape[1]) * 0.1
    for row in range(1, 8):
        th = thresholds[row]
        assert np.all(sigma[row, e_grid < th - 0.15] == 0.0)
        assert float(np.max(sigma[row, e_grid > th + 5.0])) > 0.0


def test_self_consistent_xe1_and_xe2_generation_with_zero_initial_xe2() -> None:
    """Starting from zero Xe2+, primary electrons generate both Xe+ and Xe2+ while conserving charge."""
    # Boost primary energy slightly to 40 eV and neutral density to ensure strong direct + stepwise
    # statistics within a fast 250-step CPU test while using exact physical cross sections
    spec = NSTARSpec(primary_energy_ev=40.0)
    cfg = GITDischargeConfig(
        nr=16,
        nz=16,
        dt_s=100.0e-12,
        target_pairs=4_000,
        n0_m3=5.0e17,
        initial_primary_fraction=0.40,
        initial_xe2_fraction=0.0,
        initial_neutral_density_m3=8.0e18,
        enable_mcc=True,
        enable_xe2=True,
        enable_self_consistent_neutrals=True,
        use_cuda_graph=False,
        seed=2026,
        device="cpu",
        spec=spec,
    )
    solver = GITDischargeSolver(cfg)
    assert solver.check_charge_conservation()["n_xe2"] == 0

    res = solver.run(steps=250, diag_interval=125)
    s = res.summary
    assert s["mcc_elastic_events"] > 0
    assert s["mcc_excitation_events"] > 0
    assert s["mcc_iz1_events"] > 0
    assert s["mcc_iz2_direct_events"] + s["mcc_iz2_stepwise_events"] > 0
    assert s["n_xe2_final"] > 0
    assert s["double_to_single_volume_ratio"] > 0.0
    assert s["charge_conservation"]["exact_integer_conservation"] is True
    assert s["charge_conservation"]["err_net_q_fp_ulps"] == 0
    assert np.all(np.isfinite(res.n_n_m3)) and float(np.min(res.n_n_m3)) > 0.0


# =============================================================================
# 6. End-to-End CPU/CUDA Discharge Metrics & CLI Export Validation
# =============================================================================


def test_end_to_end_cpu_metrics_and_cli_export(tmp_path: Path) -> None:
    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import bench_paper_git_discharge as cli

    out_json = tmp_path / "git_cpu.json"
    out_md = tmp_path / "git_cpu.md"
    out_npz = tmp_path / "git_cpu.npz"

    payload = cli.run_cli(
        [
            "--device",
            "cpu",
            "--nr",
            "16",
            "--nz",
            "16",
            "--target-pairs",
            "2000",
            "--dt-ps",
            "50.0",
            "--steps",
            "80",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
            "--output-snapshot",
            str(out_npz),
            "--quiet",
        ]
    )

    assert out_json.exists()
    assert out_md.exists()
    assert out_npz.exists()

    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["schema_version"] == cli.SCHEMA_VERSION
    assert parsed["magnetic_verification"]["max_stokes_flux_rel"] < 1.0e-14
    assert parsed["magnetic_verification"]["axis_max_b_t"] * 1.0e3 < 5.0

    s = parsed["summary"]
    assert s["poisson_rel_residual"] < 1.0e-11
    assert s["charge_conservation"]["exact_integer_conservation"] is True
    assert 0.0 < s["beam_flatness"] <= 1.0
    assert s["hybrid_larmor_half_width_mm"] > 0.0
    assert s["bulk_te_ev"] > 0.0
    assert s["bulk_ne_m3"] > 0.0
    assert isfinite(s["bulk_phi_v"])
    assert "nstar_reference" in parsed
    assert parsed["nstar_reference"]["thruster"] == NSTAR_TH15_REF["thruster"]

    md_text = out_md.read_text(encoding="utf-8")
    assert "NSTAR TH15 Validation Observables" in md_text
    assert "eta_d" in md_text
    assert "2 sqrt(r_Le * r_Li)" in md_text

    # Verify full 2D (nr+1, nz+1) snapshot arrays
    snap = np.load(out_npz)
    required_2d = ("phi_v", "n_e_m3", "n_xe1_m3", "n_xe2_m3", "t_e_ev", "b_r_t", "b_z_t", "psi", "n_n_m3")
    for key in required_2d:
        assert key in snap, f"Missing snapshot key {key}"
        arr = snap[key]
        assert arr.shape == (17, 17), f"{key} shape {arr.shape} != (17, 17)"
        assert np.all(np.isfinite(arr)), f"{key} has non-finite values"
    assert snap["r_mm"].shape == (17,)
    assert snap["z_mm"].shape == (17,)
    assert snap["j_beam_r"].shape == (17,)
    assert np.all(np.isfinite(snap["j_beam_r"]))
    assert payload["summary"]["poisson_rel_residual"] < 1.0e-11


@pytest.mark.skipif(not _warp_cuda_available(), reason="CUDA device required")
def test_end_to_end_cuda_graph_and_discharge_observables() -> None:
    cfg = GITDischargeConfig(
        nr=30,
        nz=32,
        dt_s=200.0e-12,
        target_pairs=15_000,
        use_cuda_graph=True,
        seed=2005,
        device="cuda",
    )
    solver = GITDischargeSolver(cfg)
    res = solver.run(steps=1_200, diag_interval=400)

    s = res.summary
    perf = res.performance
    assert perf["graph_captures"] >= 1
    assert perf["steps_per_sec"] > 0.0
    assert s["poisson_rel_residual"] < 1.0e-11
    assert s["charge_conservation"]["exact_integer_conservation"] is True
    assert s["overflow_drops_e"] == 0
    assert s["overflow_drops_i"] == 0
    assert 0.0 < s["beam_flatness"] <= 1.0
    assert s["beam_current_a"] > 0.0
    assert s["discharge_current_a"] > 0.0
    assert isfinite(s["discharge_loss_ev_per_ion"]) and s["discharge_loss_ev_per_ion"] > 0.0
    assert s["propellant_utilization"] > 0.0
    assert s["mcc_iz1_events"] > 0
    assert res.phi_v.shape == (31, 33)
    assert np.all(np.isfinite(res.phi_v))
    assert np.all(np.isfinite(res.n_e_m3))
    assert np.all(np.isfinite(res.t_e_ev))
