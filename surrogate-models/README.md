# GraPHIC Surrogate Models

Modular, apples-to-apples neural surrogate laboratory for **GraPHIC** (*Graph-Captured Plasma Hybrid-Implicit Code*). Each surrogate architecture lives in its own folder so candidate operators can be benchmarked head-to-head on identical plasma datasets, physics-aware losses, physical-unit metrics, latency, and VRAM before selecting a production architecture.

Core GraPHIC (`modern/src/cft_revival/`) stays free of any PyTorch dependency—powered by custom hand-written CUDA C++ (`.cu`) hot-path kernels (`TileSmem2DEngine`, fused super-particle, ECsim-MG, DSMC) with NVIDIA Warp as the Python GPU memory/stream/CUDA-graph host layer and CPU/auxiliary fallback. Everything PyTorch-based lives cleanly here.

## Folder Structure

```text
surrogate-models/
├── common/                     # Shared contracts, heads, losses, multi-fidelity DAG, benchmark harness
│   ├── contracts.py            # SurrogateBatch (2D grids + 2D/3D point clouds) & SurrogateOutput
│   ├── heads.py                # GlobalParamFiLM + DualPoolObjectiveHead (masked Avg + Max)
│   ├── losses.py               # PlasmaSurrogateLoss (masked MSE, sheath weighting, NLL, PINO quasi-neutrality)
│   ├── multifidelity.py        # MultiFidelitySurrogate (tier0_2d -> tier1_3d3v -> tier2_exp DAG)
│   ├── dynamics.py             # MacroStepRolloutWrapper + breathing-mode/spoke transient rollout benchmark
│   ├── dataset.py              # GraphicSurrogateDataset + SyntheticPlasmaBenchmarkDataset
│   ├── registry.py             # Auto-discovers surrogate-models/<method>/model.py
│   └── benchmark.py            # Apples-to-apples shootout trainer + physical-unit evaluator
├── ufno-2d/                    # Multi-scale 2D U-Net + FP32-safe 2D Fourier spectral bottleneck
│   ├── model.py
│   └── README.md
├── transolver/                 # ICML 2024/2025 linear O(N*G) Physics-Attention (2D grids + full 3D point clouds)
│   ├── model.py
│   └── README.md
├── scripts/
│   ├── run_shootout.py         # Steady-state head-to-head benchmark CLI across all discovered methods
│   ├── run_dynamic_shootout.py # Open-loop macro-step dynamic rollout shootout (breathing/spoke/throttle transients)
│   └── export_graphic_dataset.py  # Converts GraPHIC .npz/.json snapshots into canonical shards
└── tests/
    └── test_surrogate_models.py   # Automated verification suite
```

## Quickstart

### 1. Run the Head-to-Head Shootout (`ufno-2d` vs. `transolver`)
```bash
# Quick smoke shootout on parametric stretched-grid 2D-rz plasma benchmark
python surrogate-models/scripts/run_shootout.py --quick --device cuda

# Longer comparison with JSON + Markdown reports
python surrogate-models/scripts/run_shootout.py \
    --methods ufno-2d transolver \
    --epochs 40 \
    --num-samples 128 \
    --nr 32 --nz 64 \
    --device cuda \
    --output-json out/shootout.json \
    --output-md out/shootout.md
```

### 2. Run the Dynamic Macro-Step Rollout Shootout (Breathing Modes, Spokes & Throttle Steps)
```bash
python surrogate-models/scripts/run_dynamic_shootout.py \
    --methods ufno-2d transolver \
    --num-trajectories 96 --num-steps 20 --epochs 40 \
    --device cuda \
    --output-json out/dynamic_shootout.json \
    --output-md out/dynamic_shootout.md
```

### 3. Export Real GraPHIC Simulation Outputs
```bash
python surrogate-models/scripts/export_graphic_dataset.py \
    --input-dir out/graphic_runs/ \
    --output-dir out/graphic_surrogate_ds \
    --fidelity-id tier0_2d

python surrogate-models/scripts/run_shootout.py \
    --dataset out/graphic_surrogate_ds \
    --epochs 60 \
    --device cuda
```

### 3. Run Verification Tests
```bash
pytest surrogate-models/tests/test_surrogate_models.py -v
```

## Adding a New Surrogate Method

Create `surrogate-models/<your-method>/model.py` exposing:
```python
def build_model(
    input_channels: int = 11,
    output_channels: int = 6,
    global_param_dim: int = 6,
    num_objectives: int = 6,
    **kwargs,
) -> nn.Module:
    ...
```
whose `forward(batch: SurrogateBatch, mode: SurrogateMode = "full_field") -> SurrogateOutput` conforms to `common/contracts.py`. `common/registry.py` and `scripts/run_shootout.py` will automatically discover and benchmark it alongside `ufno-2d` and `transolver`.
