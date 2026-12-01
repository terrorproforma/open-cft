"""T3.8 production integration wiring tests for CathodePlume (T3.6), WallSurfaceEvolution (T3.7),
CudaDSMC2D (T3.2), T3.1/T3.5 flags, live runner CLI, and bare-metal L9 ablation ladder rung.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

from cft_revival.pic2d import artifacts
from cft_revival.pic2d.cathode_plume import CathodePlumeConfig
from cft_revival.pic2d.fields import MagneticFieldMap
from cft_revival.pic2d.models import (
    BoundaryPotentials,
    ChannelGeometry,
    Grid2D,
    PIC2DValidationError,
    PoissonConfig2D,
    StabilityLimits,
)
from cft_revival.pic2d.simulation import (
    CathodeConfig,
    PIC2DConfig,
    PIC2DSimulation,
    SeedPlasmaConfig,
    Simulation,
    SimulationConfig,
)
from cft_revival.pic2d.wall_surface_evolution import WallSurfaceConfig
from experiments.pic2d_cft_steady_state_v1 import run as ss_runner
from experiments.pic2d_full_physics_v1 import protocol as fp_protocol

REPO_ROOT = Path(__file__).resolve().parents[3]
LIVE_RUNNER_PATH = REPO_ROOT / "modern" / "scripts" / "brandt2016_live_runner.py"
ABLATION_PATH = REPO_ROOT / "modern" / "scripts" / "bench_paper_ablation_ladder.py"

V4_CONFIG_SHA256_CUDA = "f10772b25b030e2ba9d86cbd48b9972b9e143cce689e0b0ee8d4d6f10ccc685f"


def _load_script_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_small_plume_setup():
    geom = ChannelGeometry(
        bore_radius_m=0.0015,
        z_min_m=0.0,
        z_max_m=0.006,
        cone_start_z_m=0.004,
        exit_radius_m=0.0020,
        plume_radius_m=0.0040,
        plume_length_m=0.0040,
        body_dielectric_radius_m=0.0025,
    )
    grid = Grid2D(geom, radial_cells=8, axial_cells=20)
    b_r = np.zeros(grid.node_shape, dtype=np.float64)
    b_z = np.full(grid.node_shape, 0.05, dtype=np.float64)
    field = MagneticFieldMap(grid=grid, b_r_t=b_r, b_z_t=b_z, provenance={"source": "test_uniform"})
    cathode = CathodeConfig(
        r_inner_m=0.0025,
        r_outer_m=0.0035,
        z_start_m=0.0070,
        z_end_m=0.0090,
        electron_temperature_ev=2.0,
        current_a=0.05,
    )
    return geom, grid, field, cathode


# ---------------------------------------------------------------------------
# 1. Backwards-compatible SimulationConfig / PIC2DConfig hashes & serialization
# ---------------------------------------------------------------------------


def test_simulation_config_default_to_dict_is_bit_identical_and_preserves_v4_hash() -> None:
    assert SimulationConfig is PIC2DConfig
    assert PIC2DSimulation is Simulation

    # Sealed v4 protocol hash must remain 100% bit-identical to pre-T3.8
    v4 = fp_protocol.load_v4_protocol()
    v4_cfg = ss_runner.build_config(v4, backend="warp-cuda")
    assert artifacts.config_identity(v4_cfg) == V4_CONFIG_SHA256_CUDA

    d_v4 = v4_cfg.to_dict()
    for new_key in (
        "cathode_plume",
        "wall_surface",
        "use_cuda_dsmc",
        "particle_fp32",
        "cut_cell_wall_gpu",
    ):
        assert new_key not in d_v4

    # Default vs explicit default kwargs produce byte-for-byte identical canonical JSON
    _, grid, _, cathode = _make_small_plume_setup()
    cfg_implicit = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=200.0, exit_v=0.0),
        dt_s=1.0e-12,
        macro_weight=1.0e5,
        cathode=cathode,
    )
    cfg_explicit = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=200.0, exit_v=0.0),
        dt_s=1.0e-12,
        macro_weight=1.0e5,
        cathode=cathode,
        cathode_plume=None,
        wall_surface=None,
        use_cuda_dsmc=False,
        particle_fp32=False,
        cut_cell_wall_gpu=False,
    )
    assert cfg_implicit.to_dict() == cfg_explicit.to_dict()
    assert artifacts.config_identity(cfg_implicit) == artifacts.config_identity(cfg_explicit)

    # Disabled cathode_plume (enabled=False) also omits key from to_dict()
    cfg_cp_off = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=200.0, exit_v=0.0),
        dt_s=1.0e-12,
        macro_weight=1.0e5,
        cathode=cathode,
        cathode_plume=CathodePlumeConfig(enabled=False),
    )
    assert cfg_cp_off.to_dict() == cfg_implicit.to_dict()

    # Non-default T3.8 options serialize cleanly and alter identity
    cfg_t38 = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=200.0, exit_v=0.0),
        dt_s=1.0e-12,
        macro_weight=1.0e5,
        cathode=cathode,
        cathode_plume=CathodePlumeConfig(enabled=True),
        wall_surface=WallSurfaceConfig(material="Al2O3"),
        use_cuda_dsmc=True,
        particle_fp32=True,
        cut_cell_wall_gpu=True,
    )
    d_t38 = cfg_t38.to_dict()
    assert d_t38["cathode_plume"]["enabled"] is True
    assert d_t38["wall_surface"]["material"] == "Al2O3"
    assert d_t38["use_cuda_dsmc"] is True
    assert d_t38["particle_fp32"] is True
    assert d_t38["cut_cell_wall_gpu"] is True
    assert artifacts.config_identity(cfg_t38) != artifacts.config_identity(cfg_implicit)

    # Type validation fails closed
    with pytest.raises(PIC2DValidationError, match="cathode_plume"):
        PIC2DConfig(
            grid=grid,
            potentials=BoundaryPotentials(anode_v=200.0),
            dt_s=1.0e-12,
            macro_weight=1.0e5,
            cathode_plume={"enabled": True},  # type: ignore[arg-type]
        )
    with pytest.raises(PIC2DValidationError, match="wall_surface"):
        PIC2DConfig(
            grid=grid,
            potentials=BoundaryPotentials(anode_v=200.0),
            dt_s=1.0e-12,
            macro_weight=1.0e5,
            wall_surface="Al2O3",  # type: ignore[arg-type]
        )
    with pytest.raises(PIC2DValidationError, match="particle_fp32"):
        PIC2DConfig(
            grid=grid,
            potentials=BoundaryPotentials(anode_v=200.0),
            dt_s=1.0e-12,
            macro_weight=1.0e5,
            particle_fp32=1,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# 2. PIC2DSimulation wiring: CathodePlume (T3.6) + WallSurface (T3.7) + flags
# ---------------------------------------------------------------------------


def test_simulation_runs_with_cathode_plume_and_wall_surface_diagnostics() -> None:
    geom, grid, field, cathode = _make_small_plume_setup()
    cp_cfg = CathodePlumeConfig.from_cathode_and_geometry(cathode, geom, v_keeper_v=12.0)
    ws_cfg = WallSurfaceConfig(material="Al2O3", wall_thickness_m=1.0e-3)

    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=300.0, exit_v=0.0),
        dt_s=1.5e-12,
        macro_weight=2.0e5,
        seed=42,
        cathode=cathode,
        seed_plasma=SeedPlasmaConfig(
            density_per_m3=5.0e16,
            electron_temperature_ev=8.0,
            ion_temperature_ev=2.0,
            region="channel",
        ),
        poisson=PoissonConfig2D(method="direct"),
        limits=StabilityLimits(
            max_omega_pe_dt=1.0,
            max_omega_ce_dt=1.0,
            max_cell_debye_ratio=25.0,
            max_particle_courant=2.0,
            max_collision_probability=0.5,
        ),
        series_interval_steps=10,
        runtime_stability_check_steps=10,
        cathode_plume=cp_cfg,
        wall_surface=ws_cfg,
        use_cuda_dsmc=True,
        particle_fp32=True,
        cut_cell_wall_gpu=True,
    )

    sim = PIC2DSimulation(cfg, field, backend="cpu")
    assert sim.cathode_plume_coupler is not None
    assert sim.wall_surface_evolution is not None
    assert sim.particle_fp32 is True
    assert sim.cut_cell_wall_gpu is True
    # On CPU, cuda_dsmc gracefully reports requested=True, active=False
    dsmc_sum = sim.cuda_dsmc_summary()
    assert dsmc_sum is not None and dsmc_sum["requested"] is True and dsmc_sum["active"] is False

    # Run 20 steps with diagnostic accumulation enabled
    sim.advance(20, accumulate_from_step=0)
    assert len(sim.series) == 2

    rec = sim.series[-1]
    cp_tel = rec.cathode_plume_telemetry
    ws_tel = rec.wall_surface_telemetry
    assert cp_tel is not None
    assert ws_tel is not None
    assert rec.to_dict()["cathode_plume_telemetry"]["V_coupling_V"] == cp_tel["V_coupling_V"]
    assert rec.to_dict()["wall_surface_telemetry"]["T_wall_max_K"] == ws_tel["T_wall_max_K"]

    # Validate CathodePlume telemetry physics
    assert math.isfinite(cp_tel["V_coupling_V"]) and cp_tel["V_coupling_V"] > 0.0
    assert math.isfinite(cp_tel["V_plume_exit_V"])
    assert math.isfinite(cp_tel["R_plume_ohm"]) and cp_tel["R_plume_ohm"] > 0.0
    assert math.isfinite(cp_tel["I_cathode_A"]) and cp_tel["I_cathode_A"] >= 0.0
    assert sim.cathode_plume_telemetry() == cp_tel
    assert sim.cathode_plume_summary() is not None

    # Validate WallSurfaceEvolution telemetry physics
    assert math.isfinite(ws_tel["gross_erosion_mm_khr"]) and ws_tel["gross_erosion_mm_khr"] >= 0.0
    assert math.isfinite(ws_tel["net_erosion_mm_khr"])
    assert ws_tel["net_erosion_mm_khr"] <= ws_tel["gross_erosion_mm_khr"] + 1.0e-12
    assert math.isfinite(ws_tel["T_wall_max_K"]) and ws_tel["T_wall_max_K"] >= ws_cfg.ambient_temp_k
    assert 0.55 < ws_tel["f_see_mean"] <= 1.0
    assert 0.0 < ws_tel["alpha_E_mean"] <= 1.0
    ws_summary = sim.wall_surface_summary()
    assert ws_summary is not None
    assert len(ws_summary["wall_temp_k"]) == sim.wall_surface_evolution.n_segments
    assert len(ws_summary["see_suppression"]) == sim.wall_surface_evolution.n_segments

    # Also verify active sputtering regime (energetic ions > 45 eV Al2O3 threshold) yields net < gross
    step_out = sim.wall_surface_evolution.step(
        1.0e-6,
        ion_flux_m2_s=1.0e21,
        ion_impact_energy_ev=250.0,
        electron_temperature_ev=15.0,
        steady_thermal=True,
    )
    tel_hot = Simulation._format_wall_surface_telemetry(step_out)
    assert tel_hot["gross_erosion_mm_khr"] > 0.0
    assert tel_hot["net_erosion_mm_khr"] < tel_hot["gross_erosion_mm_khr"]
    assert tel_hot["redeposition_fraction"] > 0.0
    assert tel_hot["T_wall_max_K"] > ws_cfg.ambient_temp_k
    assert 0.55 < tel_hot["f_see_mean"] <= 1.0

    # Auxiliary state checkpoint export / restore round-trip
    aux = sim.export_b1_b3_state()
    assert "cathode_plume_state" in aux and "wall_surface_state" in aux
    sim2 = PIC2DSimulation(cfg, field, backend="cpu")
    sim2.load_b1_b3_state(aux)
    assert math.isclose(
        sim2.cathode_plume_telemetry()["V_coupling_V"],
        sim.cathode_plume_telemetry()["V_coupling_V"],
        rel_tol=1.0e-12,
    )
    assert np.allclose(sim2.wall_surface_evolution.wall_temp_k, sim.wall_surface_evolution.wall_temp_k)


# ---------------------------------------------------------------------------
# 3. brandt2016_live_runner.py CLI flags & telemetry formatting
# ---------------------------------------------------------------------------


def test_brandt2016_live_runner_arg_parser_and_t3_telemetry(tmp_path: Path) -> None:
    runner_mod = _load_script_module("brandt2016_live_runner_t38_test", LIVE_RUNNER_PATH)
    parser = runner_mod.build_arg_parser()

    # Defaults are all False for new T3.8 flags
    base_args = parser.parse_args(["--run-dir", str(tmp_path / "base")])
    assert base_args.cathode_plume is False
    assert base_args.wall_surface is False
    assert base_args.cuda_dsmc is False
    assert base_args.particle_fp32 is False
    assert base_args.cut_cell_wall_gpu is False

    # All 5 new flags parse cleanly together
    t3_args = parser.parse_args(
        [
            "--run-dir",
            str(tmp_path / "t3"),
            "--cathode-plume",
            "--wall-surface",
            "--cuda-dsmc",
            "--particle-fp32",
            "--cut-cell-wall-gpu",
        ]
    )
    assert t3_args.cathode_plume is True
    assert t3_args.wall_surface is True
    assert t3_args.cuda_dsmc is True
    assert t3_args.particle_fp32 is True
    assert t3_args.cut_cell_wall_gpu is True

    # Verify _attach_t3_diagnostics produces valid strict JSON for status/telemetry/snapshot
    geom, grid, field, cathode = _make_small_plume_setup()
    cfg = PIC2DConfig(
        grid=grid,
        potentials=BoundaryPotentials(anode_v=250.0, exit_v=0.0),
        dt_s=1.5e-12,
        macro_weight=2.0e5,
        cathode=cathode,
        seed_plasma=SeedPlasmaConfig(density_per_m3=5.0e16, electron_temperature_ev=6.0, region="channel"),
        limits=StabilityLimits(
            max_omega_pe_dt=1.0,
            max_omega_ce_dt=1.0,
            max_cell_debye_ratio=25.0,
            max_particle_courant=2.0,
        ),
        series_interval_steps=5,
        runtime_stability_check_steps=5,
        cathode_plume=CathodePlumeConfig.from_cathode_and_geometry(cathode, geom),
        wall_surface=WallSurfaceConfig(material="Al2O3"),
        use_cuda_dsmc=True,
        particle_fp32=True,
        cut_cell_wall_gpu=True,
    )
    sim = Simulation(cfg, field, backend="cpu")
    sim.advance(5, accumulate_from_step=0)

    row: dict = {}
    snap: dict = {}
    status_extra = runner_mod._attach_t3_diagnostics(sim, row, snap)
    for key in ("V_coupling_V", "V_plume_exit_V", "T_wall_max_K", "f_see_mean", "cuda_dsmc_active"):
        assert key in row
    for key in ("cathode_plume", "wall_surface", "cuda_dsmc", "t3_runtime_flags"):
        assert key in snap
        assert key in status_extra
    # Ensure strict JSON serialization (allow_nan=False) succeeds with zero NaN/Inf
    json.dumps(runner_mod._json_safe(row), allow_nan=False)
    json.dumps(runner_mod._json_safe(snap), allow_nan=False)
    json.dumps(runner_mod._json_safe(status_extra), allow_nan=False)


# ---------------------------------------------------------------------------
# 4. bench_paper_ablation_ladder.py --dry-run --include-baremetal (L0..L9)
# ---------------------------------------------------------------------------


def test_ablation_ladder_dry_run_include_baremetal_validates_l0_to_l9(tmp_path: Path) -> None:
    bench = _load_script_module("bench_paper_ablation_ladder_t38_test", ABLATION_PATH)

    # Aliases resolve cleanly to L9_baremetal_full_t12_fp32
    for alias in ("L9", "baremetal", "fp32", "L9_baremetal_full_t12_fp32"):
        resolved = bench.resolve_rungs(alias)
        assert [r.rung_id for r in resolved] == ["L9_baremetal_full_t12_fp32"]

    out_json = tmp_path / "ablation_l0_l9.json"
    out_md = tmp_path / "ablation_l0_l9.md"
    rc = bench.main(
        [
            "--dry-run",
            "--preset",
            "brandt_1.4m",
            "--quick",
            "--include-baremetal",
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
    assert out_json.exists() and out_md.exists()

    doc = json.loads(out_json.read_text(encoding="utf-8"))
    rungs = doc["rungs"]
    assert len(rungs) == 10
    assert [r["short_id"] for r in rungs] == [f"L{k}" for k in range(10)]
    assert all(r["status"] == "dry_run_validated" for r in rungs)

    l9 = rungs[-1]
    assert l9["rung_id"] == "L9_baremetal_full_t12_fp32"
    assert l9["comparable_to_full_physics"] is True
    flags = l9["flags"]
    assert flags["exact_ecsim"] is True
    assert flags["shape_order"] == 2
    assert flags["step_graph_configured"] is True
    assert flags["t11_cuda_mg_active"] is True
    assert flags["t13_async_sync_active"] is True
    assert flags["coulomb_ordering_mode"] == "radix-hash"
    assert flags["t21_cutcell_active"] is True
    assert flags["t23_darwin_em_active"] is True
    assert flags["t12_super_kernel_requested"] is True
    assert flags["t12_fp32_compute"] is True
    assert flags["particle_fp32"] is True
    assert flags["cut_cell_wall_gpu"] is True

    # Double-check the full physics config object built for L9
    geom = bench.build_brandt_geometry("brandt2016-divergent")
    grid = Grid2D(geom, radial_cells=51, axial_cells=205)
    macro_w = bench.compute_macro_weight_for_target_particles(geom, target_particles=1_440_000)
    spec_l9 = bench.RUNG_BY_ID["L9_baremetal_full_t12_fp32"]
    cfg_l9, xs_l9, _ = bench.build_rung_config(spec_l9, grid=grid, dt_ps=4.0, macro_weight=macro_w)
    assert cfg_l9.exact_ecsim_active and cfg_l9.shape_order == 2
    assert cfg_l9.mcc is not None and cfg_l9.mcc.collision_set is not None
    assert cfg_l9.mcc.collision_set.to_dict()["name"] == "xe_collision_set_v2"
    assert not xs_l9.is_legacy_set
    assert cfg_l9.local_ecdi_active
    assert cfg_l9.coulomb is not None and cfg_l9.coulomb.ordering_mode == "radix-hash"
    assert cfg_l9.cut_cell_active and cfg_l9.darwin_em_active
    assert cfg_l9.super_particle_active and cfg_l9.super_particle.fp32_compute is True
    assert cfg_l9.particle_fp32 is True and cfg_l9.cut_cell_wall_gpu is True
