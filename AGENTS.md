# AGENTS.md — AI Agent Operational Guide for GraPHIC

This repository contains **GraPHIC** (*Graph-Captured Plasma Hybrid-Implicit Code*), a standalone GPU-native kinetic plasma simulator for electric propulsion. Follow this guide to inspect, run, modify, and verify simulations accurately without guessing APIs or breaking invariants.

---

## 1. Repository Map

- `README.md` — High-level overview, benchmarks, and 3D renders
- `HOW_TO_USE.md` — Complete human + agent setup, CLI, and Python API handbook
- `modern/pyproject.toml` — Pure-Python `setuptools` package (`graphic-pic`)
- `modern/src/graphic/__init__.py` — Public namespace (`import graphic; from graphic.pic2d import ...`) aliasing `cft_revival.pic2d`
- `modern/src/cft_revival/pic2d/` — Core solvers (custom hand-written `.cu` CUDA C++ hot-path kernels + NVIDIA Warp host/CUDA-graph runtime and CPU/auxiliary fallback)
- `modern/src/cft_revival/orbit_mc/` — Bicubic magnetic-flux (`PsiBicubicField`) and SHA-256 provenance utilities
- `modern/spec/pic2d/` — SHA-256-pinned LXCat/Phelps/Miller cross-section tables and benchmark specs
- `modern/scripts/bench_paper_*.py` — 13 turnkey CLI benchmark runners (all support `--quick`, `--device cuda|cpu`, `--output-json`)
- `modern/examples/README.md` — Quickstart `--quick` command table across thruster families
- `modern/tests/pic2d/` — `1,448` automated CPU + CUDA verification tests
- `modern/paper/` — 29-page LaTeX/PDF publication manuscript (`GraPHIC_GPU_Kinetic_Plasma_Simulation.{pdf,tex,md}`, `references.bib`, `figures/`)
- `modern/visualization/graphic_3d_showcase.html` — Offline interactive WebGL2 3D viewer

---

## 2. Environment & Setup Commands

```bash
# One-line PyPI install (no clone needed, ~1.2 MB universal pure-Python wheel)
pip install graphic-pic

# Editable install from repo root (pure Python, no CMake required)
pip install -e ".[viz,test]"

# Running without install:
# Linux/macOS:
export PYTHONPATH=modern/src:modern
# Windows PowerShell:
$env:PYTHONPATH = "modern\src;modern"

# Verify GPU, bundled cross-sections, and CLI presets
graphic info --json
graphic list
graphic run git-optics --quick --device cuda
```

---

## 3. Canonical CLI Execution Pattern

**Always start with `--quick`** to verify parameters, runtime, and output JSON schema before launching a full production run:

```bash
python modern/scripts/bench_paper_powis2025.py --quick --device cuda --output-json out/powis_quick.json
python modern/scripts/bench_paper_git_optics.py --quick --device cuda --output-json out/optics_quick.json
python modern/scripts/bench_paper_git_discharge.py --quick --device cuda --output-json out/git_quick.json
python modern/scripts/bench_paper_charoy2019.py --quick --device cuda --output-json out/charoy_quick.json
python modern/scripts/bench_paper_spt100.py --quick --device cuda --output-json out/spt100_quick.json
python modern/scripts/bench_paper_penning_spoke.py --quick --device cuda --output-json out/penning_quick.json
python modern/scripts/bench_paper_magnetic_nozzle.py --quick --device cuda --output-json out/nozzle_quick.json
python modern/scripts/bench_paper_electrospray.py --quick --device cuda --output-json out/espray_quick.json
python modern/scripts/bench_paper_3d3v_spokes.py --quick --device cuda --output-json out/spokes_quick.json
python modern/scripts/bench_paper_energy_conservation.py --quick --device cuda --output-json out/ecsim_quick.json
python modern/scripts/bench_paper_turner2013.py --quick --device cuda --output-json out/turner_quick.json
python modern/scripts/bench_paper_ablation_ladder.py --quick --device cuda --output-json out/ablation_quick.json
```

Run `python modern/scripts/<script>.py --help` to inspect exact flags before invoking any script.

---

## 4. Verified Python API Entrypoints

Use these exact classes and `.run(...)` signatures (all live under `graphic.pic2d.*` or equivalently `cft_revival.pic2d.*`):

| Module | Config Class | Solver / Runner Class | `.run(...)` Signature |
| :--- | :--- | :--- | :--- |
| `graphic.pic2d.git_ion_optics` | `NSTAROpticsConfig(..., device="cuda")` | `NSTAROpticsSolver(cfg)` | `.run(total_steps=int, diag_interval=int)` → `GITOpticsRunResult` |
| `graphic.pic2d.git_discharge` | `GITDischargeConfig(..., device="cuda")` | `GITDischargeSolver(cfg)` | `.run(steps=int \| None, duration_us=float \| None)` → `GITRunResult` |
| `graphic.pic2d.landmark_hall_2d` | `LandmarkHall2DConfig(..., device="cuda")` | `LandmarkHall2DSolver(cfg)` | `.run(n_steps=int, diag_interval=int)` → `LandmarkRunResult` |
| `graphic.pic2d.landmark_penning_2d` | `LandmarkPenning2DConfig(..., device="cuda")` | `LandmarkPenning2DSolver(cfg)` | `.run(n_steps=int, diag_interval=int)` → `PenningRunResult` |
| `graphic.pic2d.powis2025_tile` | `Powis2025TileConfig(...)` | `Powis2025TileSolver(cfg)` | `.run(n_steps=int, ...)` → `dict[str, Any]` (`1×–8×` GPU `500 µs` Penning) |
| `graphic.pic2d.cuda_tile_engine` | `TileSmem2DEngine` (singleton via `get_tile_smem_2d_engine()`) | `TileSmem2DEngine` | SMEM FFT/DST-I + multi-SM PCR, variable-coeff axial PCR, adaptive dual-path push+deposit, `deposit_cic_unsorted_int64` |
| `graphic.pic2d.magnetic_nozzle` | `MagneticNozzleConfig(..., device="cuda")` | `MagneticNozzleSolver(cfg)` | `.run(total_steps=int, diag_interval=int)` → `MagneticNozzleResult` |
| `graphic.pic2d.electrospray_p3m` | `ElectrosprayConfig(p3m=P3MConfig(...), device="cuda")` | `ElectrosprayP3MSimulation(cfg)` | `.run(verbose=bool)` → `dict[str, Any]` |
| `graphic.pic2d.simulation` | `PIC2DConfig(...)` (or `annular_hall.build_spt100_pic_config(...)`) | `PIC2DSimulation(cfg, field, cross_sections=..., backend="warp-cuda", device="cuda:0", step_graph=True)` | `.run(steps=int)` → `SimulationState` |
| `graphic.pic2d.warp_azimuthal_3d` | `WarpAzimuthal3DConfig(...)` | `WarpAzimuthal3DEngine(masks, cfg, ...)` | stepped via engine methods; see `bench_paper_3d3v_spokes.py` |

---

## 5. Non-Negotiable Invariants & Gotchas for Agents

1. **Do NOT fabricate or bypass physics:** Never use artificial vacuum permittivity ($\varepsilon_0$ scaling) or artificial ion mass-ratio scaling unless explicitly requested for a controlled ablation.
2. **Respect SHA-256-pinned cross sections:** Files in `modern/spec/pic2d/*.json` are hash-verified at runtime (`cross_sections_xe.py`, `mcc.py`, `ion_mcc.py`). Do not hand-edit JSON tables without regenerating via their builder scripts and updating hashes.
3. **Backend naming distinction:** Specialized thruster configs use `device="cuda"` / `"cpu"`. General `PIC2DSimulation` uses `backend="warp-cuda"` / `"warp-cpu"` / `"cpu"` plus `device="cuda:0"`.
4. **CUDA graph debugging:** When debugging kernel crashes or NaNs, temporarily pass `--no-cuda-graph` (`use_cuda_graph=False` / `step_graph=False`) so CUDA raises synchronous errors at the offending kernel. Re-enable graph capture for performance runs.
5. **CPU vs. GPU budgets:** Never run full multi-microsecond (`>10,000` step, `>10^6` particle) campaigns on `--device cpu` unless specifically benchmarking CPU baselines; use `--quick` on CPU or run on CUDA.
6. **PowerShell on Windows:** Use `;` (not `&&`) to chain commands in Windows PowerShell 5.1.

---

## 6. Verification Checklist After Any Edit

```bash
# 1. Collection sanity (~1.5 s, expects 1,448 tests, 0 errors)
pytest modern/tests/pic2d --collect-only -q

# 2. Targeted tests for the module you modified
pytest modern/tests/pic2d/test_pic2d_<module>.py -q

# 3. Cross-regime GPU + CPU smoke
pytest modern/tests/pic2d/test_pic2d_git_optics.py \
       modern/tests/pic2d/test_pic2d_electrospray_p3m.py \
       modern/tests/pic2d/test_pic2d_magnetic_nozzle.py \
       modern/tests/pic2d/test_pic2d_spt100_annular.py -q
```
