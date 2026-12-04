# GraPHIC MDO — Asynchronous Multi-Fidelity Surrogate-Assisted Electric Propulsion Optimization

`MDO/` is GraPHIC's standalone **Multi-Objective Design Optimization** framework for kinetic GPU PIC-MCC electric propulsion thrusters. Every physics evaluation simultaneously advances the Pareto front **and** exports canonical 2D plasma-field `.npz` episodes (`grid_inputs`, `plasma_mask`, `target_fields`, `global_params`, `target_objectives`) directly consumable by `surrogate-models/` (`ufno-2d`, `transolver`, and future neural operators).

---

## 1. Architecture: 3-Stage Asynchronous Multi-Fidelity SA-MDO

```text
Stage 1: Space-Filling DoE (Wave 0)
  plan_campaign.py --stage doe (Owen-scrambled Sobol / Maximin LHS / Halton + pinned nominal)
        │
        ▼  plan.json  ──►  1x Local GPU (run_local_mdo.py)  OR  N× GCP Spot GPUs (launch_gcp_mdo.py)
        │
        ▼  Atomic file-per-design ledger (zero lock contention, preemption-safe):
           results/<id>.json  +  episodes/episode_<id>.npz  +  previews/<id>.json  +  status/shard_XX.json
        │
Stage 2: Surrogate-Assisted NSGA-II + Active Learning (Wave 1, 2, ...)
  ┌─► Train neural operator shootout (surrogate-models/scripts/run_shootout.py) OR fit built-in
  │   pure-NumPy Matérn-3/2 RBF + kNN epistemic uncertainty predictor (zero extra deps)
  │     │
  │     ▼  plan_campaign.py --stage active-learning --existing-dir <campaign_dir>
  │        • 60% Pareto Exploitation: Deb feasibility-first NSGA-II over surrogate (10,000+ evals/s)
  │        • 40% Uncertainty Exploration: Dense 2,048-pt Sobol pool scored by GP/kNN uncertainty
  │        • Greedy maximin farthest-point selection to prevent batch clumping across GPU shards
  └─────┘  Append w{wave:02d}_d{idx:04d} batch to plan.json & dispatch next GPU wave
        │
Stage 3: Multi-Fidelity Verification Gate
  quick (smoke, ~1–5 s) ──► tier0 (fast 2D kinetic screening, ~10–60 s) ──► tier1 (full-resolution
  physics verification on rank-0 Pareto designs; optional 3D3V spoke verification for Hall thrusters)
```

---

## 2. Why Asynchronous SA-MDO Beats Monolithic OpenMDAO / HEEDS Here

Classical MDO frameworks (OpenMDAO, HEEDS, Dakota) were built around either **differentiable deterministic ODE/PDE chains** or **synchronous master-worker scalar loops**. Kinetic GPU PIC-MCC coupled with neural operator training breaks those assumptions:

| Engineering Dimension | Monolithic OpenMDAO / HEEDS | GraPHIC Asynchronous SA-MDO |
| :--- | :--- | :--- |
| **Stochastic PIC-MCC Noise & Discontinuous Constraints** | Finite-difference gradients / SQP fail on Monte Carlo macroparticle noise and sharp cliffs (electron backstreaming saddle, magnetic detachment). | Gradient-free Deb feasibility-first NSGA-II + Matérn-3/2 RBF/neural surrogate handles noisy, discontinuous kinetic landscapes natively. |
| **Spot GPU Preemption Tolerance** | Master coordinator or shared SQLite/HDF5 database corrupts or loses in-flight generations on preemption. | **Stateless atomic file-per-design ledger** (`results/<id>.json` + `episodes/episode_<id>.npz`). Preempting any Spot GPU shard loses zero completed designs; `--resume` picks up immediately. |
| **Cloud Parallelism** | Synchronous generation barriers idle fast GPUs waiting for the slowest design (e.g., high-density plasma runs taking 2× longer). | Wave-based asynchronous shards partition `plan.json` across `N` Spot GPUs with independent `status/shard_XX.json` heartbeats and zero cross-worker locks. |
| **Neural Surrogate Data Synergy** | Scalar-only black-box objective wrappers discard full 2D spatial plasma fields (`phi`, `n_e`, `n_i`, `T_e`, `v_ir`, `v_iz`). | Every MDO evaluation emits a full 11-channel input / 6-channel target `.npz` episode + `episodes/manifest.json` ready for `surrogate-models/scripts/run_shootout.py`. |
| **Inner-Loop Evaluation Throughput** | Tight coupling forces expensive solver calls inside the optimizer loop. | Decoupled surrogate NSGA-II runs 10,000+ constrained evaluations in seconds (`~0.55 ms/eval` on neural surrogates), reserving GPU-hours strictly for high-value batch waves. |
| **Deployment Footprint & Licensing** | Commercial licenses (HEEDS) or heavy MPI/PETSc stacks. | Pure Python + NumPy core (`MDO/core/`), zero license fees, runs identically on a single workstation GPU or 8–32 GCP Spot Vertex AI shards. |

---

## 3. Thruster MDO Problem Spaces

All problem definitions live in `MDO/problems/` and obey GraPHIC's strict physics invariants (unscaled vacuum permittivity $\varepsilon_0$, true propellant ion mass, SHA-256-pinned LXCat/Phelps cross sections).

### 3.1 `git_optics` — NSTAR 30 cm Gridded Ion Thruster (8D Ion-Optics + CEX Erosion)

- **Solver:** `NSTAROpticsSolver` (`graphic.pic2d.git_ion_optics`)
- **Design Variables (8D):**

| Variable | Range | Scale | Units | Description |
| :--- | :---: | :---: | :---: | :--- |
| `v_screen_v` | `[700.0, 1600.0]` | linear | V | Screen grid potential |
| `v_accel_v` | `[-350.0, -80.0]` | linear | V | Accelerator grid negative potential |
| `r_screen_mm` | `[0.72, 1.02]` | linear | mm | Screen aperture radius |
| `r_accel_mm` | `[0.42, 0.74]` | linear | mm | Accelerator aperture radius |
| `l_gap_mm` | `[0.45, 1.10]` | linear | mm | Inter-grid acceleration gap |
| `t_screen_mm` | `[0.25, 0.55]` | linear | mm | Screen grid thickness |
| `t_accel_mm` | `[0.35, 0.75]` | linear | mm | Accelerator grid thickness |
| `n0_m3` | `[8.0e16, 4.5e17]` | log | m⁻³ | Upstream discharge plasma density |

- **Objectives (4):** Maximize `thruster_thrust_mn` (mN, ref `5.0`), Maximize `exit_v_iz_kms` (km/s, ref `20.0`), Minimize `theta_95_deg` (deg, ref `45.0`), Minimize `accel_barrel_erosion_mm_khr` (mm/khr, ref `0.25`).
- **Hard Constraints (2):** `phi_saddle_v <= -5.0 V` (block electron backstreaming), `direct_impingement_pct <= 1.0 %` (prevent grid impingement).
- **Fidelity Presets:** `quick` (`24×128`, 600 steps), `tier0` (`32×192`, 6,000 steps), `tier1` (`48×322`, 20,000 steps).

### 3.2 `magnetic_nozzle` — Helicon / Magnetic Nozzle (6D Plume Acceleration & Detachment)

- **Solver:** `MagneticNozzleSolver` (`graphic.pic2d.magnetic_nozzle`)
- **Design Variables (6D):**

| Variable | Range / Choices | Scale | Units | Description |
| :--- | :---: | :---: | :---: | :--- |
| `r_throat_mm` | `[10.0, 25.0]` | linear | mm | Plasma throat radius |
| `r_coil_mm` | `[22.0, 55.0]` | linear | mm | Magnetic nozzle coil radius |
| `b0_mt` | `[15.0, 80.0]` | linear | mT | Peak throat axial magnetic field |
| `te0_ev` | `[8.0, 30.0]` | linear | eV | Upstream electron temperature |
| `n0_m3` | `[5.0e15, 5.0e16]` | log | m⁻³ | Throat plasma density |
| `propellant` | `{"Ar", "Kr", "Xe"}` | choice | — | Propellant gas |

- **Objectives (4):** Maximize `f_total_mn` (mN, ref `0.01`), Maximize `thrust_augmentation_ratio` (ref `0.95`), Maximize `mach_exit` (ref `1.0`), Minimize `theta_ion_deg` (deg, ref `55.0`).
- **Hard Constraint (1):** `detachment_deficit_deg >= 0.0 deg` (positive inward ion detachment, $\theta_{\text{ion}} < \theta_B$).
- **Fidelity Presets:** `quick` (`32×64`, 600 steps), `tier0` (`48×96`, 25,000 steps), `tier1` (`64×128`, 100,000 steps).

### 3.3 `spt100` — Annular Hall Thruster SPT-100 Family (7D Geometric, Magnetic & Operating)

- **Solver:** `PIC2DSimulation` + `annular_hall.py` (`graphic.pic2d.simulation`, Exact ECsim-MG)
- **Design Variables (7D):**

| Variable | Range / Choices | Scale | Units | Description |
| :--- | :---: | :---: | :---: | :--- |
| `v_discharge_v` | `[200.0, 450.0]` | linear | V | Anode discharge voltage |
| `mass_flow_mg_s` | `[2.5, 7.5]` | linear | mg/s | Anode xenon mass flow |
| `peak_br_mt` | `[12.0, 32.0]` | linear | mT | Peak exit radial magnetic field |
| `channel_length_mm` | `[20.0, 32.0]` | linear | mm | Discharge channel length |
| `channel_width_mm` | `[11.0, 20.0]` | linear | mm | Annular channel width |
| `inner_radius_mm` | `[30.0, 40.0]` | linear | mm | Inner ceramic bore radius |
| `wall_eps_r` | `{4.5, 6.5, 9.8}` | choice | — | Ceramic wall relative permittivity (BN / BNSiO₂ / Al₂O₃) |

- **Objectives (4):** Maximize `thrust_mn` (mN, ref `10.0`), Maximize `anode_isp_s` (s, ref `500.0`), Maximize `peak_viz_kms` (km/s, ref `5.0`), Minimize `divergence_deg` (deg, ref `65.0`).
- **Hard Constraint (1):** `anode_efficiency >= 0.10`.
- **Fidelity Presets:** `quick` (`grid_scale=0.4`, 250 steps), `tier0` (`grid_scale=0.6`, 20,000 steps), `tier1` (`grid_scale=1.0`, 100,000 steps).

---

## 4. Local Quickstart & CLI Reference

### 4.1 One-Command Ad-Hoc Smoke Sweep (`--quick`)

```bash
python MDO/scripts/run_local_mdo.py \
  --problem git_optics --n 4 --fidelity quick --device cuda \
  --campaign-dir MDO/campaigns/git_smoke
```

### 4.2 Full 3-Stage Local Campaign Workflow

```bash
# Stage 1: Plan Wave 0 Sobol DoE (pinned nominal at w00_d0000 + 31 Sobol points)
python MDO/scripts/plan_campaign.py \
  --problem git_optics --campaign-id git_tier0_v1 --fidelity tier0 \
  --stage doe --n 32 --doe-method sobol --seed 42 \
  --output MDO/campaigns/git_tier0_v1/plan.json

# Execute Wave 0 sequentially on local GPU (preemption/Ctrl+C safe with --resume)
python MDO/scripts/run_local_mdo.py \
  --plan MDO/campaigns/git_tier0_v1/plan.json --device cuda --resume

# Summarize Wave 0 Pareto front & dominated hypervolume
python MDO/scripts/summarize_campaign.py \
  --campaign-dir MDO/campaigns/git_tier0_v1 \
  --output-md MDO/campaigns/git_tier0_v1/summary_w00.md \
  --output-json MDO/campaigns/git_tier0_v1/summary_w00.json

# Stage 2: Propose Wave 1 Active Learning batch (60% NSGA-II Pareto + 40% uncertainty)
python MDO/scripts/plan_campaign.py \
  --problem git_optics --stage active-learning --n 32 \
  --existing-dir MDO/campaigns/git_tier0_v1 --exploit-fraction 0.6 \
  --output MDO/campaigns/git_tier0_v1/plan.json

# Execute ONLY the newly appended Wave 1 designs (Wave 0 skipped automatically by --resume)
python MDO/scripts/run_local_mdo.py \
  --plan MDO/campaigns/git_tier0_v1/plan.json --device cuda --resume

# Re-summarize after Wave 1 to track hypervolume gain
python MDO/scripts/summarize_campaign.py \
  --campaign-dir MDO/campaigns/git_tier0_v1 \
  --output-md MDO/campaigns/git_tier0_v1/summary_w01.md
```

### Campaign Directory Layout

```text
MDO/campaigns/<campaign_id>/
├── plan.json                     # Canonical wave-by-wave design manifest (schema_version: 1)
├── ledger.csv                    # Flat spreadsheet of all completed params, objectives, constraints
├── results/
│   └── w00_d0000.json            # Atomic per-design result record (params, objectives, cv, wall_time)
├── episodes/
│   ├── manifest.json             # GraphicSurrogateDataset manifest for surrogate-models/
│   └── episode_w00_d0000.npz     # 11-ch grid_inputs + 6-ch target_fields + plasma_mask + scalars
├── previews/
│   └── w00_d0000.json            # Downsampled <= 32x48 (phi_v, log10_ne, te_ev, v_iz_kms) for viewer
└── status/
    └── shard_00.json             # Live worker heartbeat (state, current_design_id, ok/err counts)
```

---

## 5. GCP Spot Vertex AI Workflow & Estimated Costs

For large `tier0` / `tier1` campaigns (64–256+ designs), GraPHIC shards `plan.json` across parallel **GCP Spot Vertex AI Custom Jobs** backed by a Google Cloud Storage bucket (`gs://<bucket>/mdo/<campaign_id>/`):

1. **Plan locally** with `MDO/scripts/plan_campaign.py` and submit to GCP Spot Vertex AI:
   ```bash
   # Preview cost & job spec first (--dry-run), then remove --dry-run to submit
   python MDO/scripts/launch_gcp_mdo.py submit \
     --plan MDO/campaigns/git_tier0_v1/plan.json \
     --gpu a100 --shards 8 --region us-central1 --timeout-s 7200 --dry-run

   # Check live Vertex AI job state & shard progress
   python MDO/scripts/launch_gcp_mdo.py status \
     --manifest MDO/campaigns/git_tier0_v1/campaign_gcp_manifest.json

   # Pull completed results, episodes, and previews locally
   python MDO/scripts/launch_gcp_mdo.py fetch \
     --manifest MDO/campaigns/git_tier0_v1/campaign_gcp_manifest.json \
     --out-dir MDO/campaigns/git_tier0_v1
   ```
2. **Sharded Spot execution:** Each of the `K` GPU shards claims `design_index % K == shard_index`, checks GCS for `results/<id>.json` before every run, evaluates on CUDA, and syncs `results/<id>.json`, `episodes/episode_<id>.npz`, `previews/<id>.json`, and `status/shard_XX.json` immediately after each design.
3. **Zero-loss preemption recovery:** If GCP reclaims a Spot GPU mid-wave, simply re-submit; already-synced designs in GCS are skipped cleanly.
4. **Iterate Stage 2 waves:** Fetch `results/` (lightweight JSONs, <1 MB total), run `plan_campaign.py --stage active-learning`, and dispatch Wave 1/Wave 2 to Spot GPUs.

### Estimated GCP Spot GPU Costs

Approximate wall times and Spot costs aligned with `modern/scripts/gcp_fanout.py` and `build_viewer_snapshot.py` (Spot rates: L4 ≈ `$0.70/GPU-hr`, A100 ≈ `$2.63/GPU-hr`, H100 ≈ `$8.18/GPU-hr`):

| Campaign Preset | Problem & Fidelity | Designs | Est. Time / Design (A100 / H100) | 8× Spot GPU Wall Clock | Est. Spot Cost (USD, A100) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Fast GIT Screening | `git_optics` (`tier0`) | 64 | ~10–15 s | ~2 min | **~$0.50 – $0.80** |
| Production GIT + AL | `git_optics` (`tier1`, 2 waves) | 128 | ~35–45 s | ~10 min | **~$3.30 – $4.20** |
| Helicon Nozzle DoE + AL | `magnetic_nozzle` (`tier0`, 2 waves) | 96 | ~25–45 s | ~8 min | **~$1.80 – $3.20** |
| SPT-100 Hall Screening | `spt100` (`tier0`) | 64 | ~45–90 s | ~12 min | **~$2.10 – $4.20** |
| Full SPT-100 Verification | `spt100` (`tier1`, top-16 Pareto) | 16 | ~4–7 min | ~14 min | **~$2.80 – $5.00** |

> [!TIP]
> Always validate a new parameter range or constraint definition with `run_local_mdo.py --fidelity quick --n 4` before dispatching a multi-shard GCP Spot wave.

---

## 6. Live Campaign Viewer

Inspect running or completed campaigns (local folder or live GCS bucket) — including shard heartbeats, Pareto scatter plots, hypervolume convergence across waves, and interactive 2D plasma field previews (`phi_v`, `log10_ne`, `te_ev`, `v_iz_kms`):

```bash
# Live local interactive web viewer (stdlib-only HTTP server)
python MDO/scripts/serve_viewer.py \
  --local-dir MDO/campaigns/git_tier0_v1 --port 8765

# Or watch a live GCP Spot campaign bucket (polls results/previews/status every 15 s)
python MDO/scripts/serve_viewer.py \
  --gcs-bucket opencft-runs-853160588996 \
  --campaign git_tier0_v1 --port 8765 --poll-s 15

# Build a self-contained static JSON snapshot + offline HTML dashboard
python MDO/scripts/build_viewer_snapshot.py \
  --campaign-dir MDO/campaigns/git_tier0_v1 \
  --output-json MDO/campaigns/git_tier0_v1/snapshot.json \
  --output-html MDO/campaigns/git_tier0_v1/dashboard.html
```

---

## Accessing & Monitoring GCP Campaigns From Another Computer

> [!NOTE]
> **100% Autonomous Cloud Execution:** Once `launch_gcp_mdo.py submit` finishes, all Vertex AI Spot GPU shards run entirely on GCP and stream results directly to GCS. You can **shut down or disconnect the launching workstation immediately** and monitor, resume, or fetch the campaign from any other machine.

### 1. Clone (or Pull) the Repo & Authenticate `gcloud`

**Linux / macOS:**

```bash
git clone https://github.com/terrorproforma/GraPHIC.git && cd GraPHIC   # already cloned? run: git pull
gcloud auth login
gcloud config set project airy-semiotics-515102-i1
```

**Windows PowerShell:**

```powershell
git clone https://github.com/terrorproforma/GraPHIC.git; Set-Location GraPHIC   # already cloned? run: git pull
gcloud auth login
gcloud config set project airy-semiotics-515102-i1
```

### 2. Open the Live GCS-Polling MDO Dashboard

Works identically on **Linux, macOS, and Windows PowerShell**. Automatically displays all in-progress GPU shards, completed designs, Pareto front, and 2D plasma heatmaps with **zero heavy `.npz` downloads** during live polling:

```bash
# Local browser (opens http://127.0.0.1:8765/)
python MDO/scripts/serve_viewer.py --gcs-bucket opencft-runs-853160588996 --campaign git_optics_2560_w0 --port 8765

# Expose on LAN / Tailscale for phones & tablets (http://<machine-ip>:8765/)
python MDO/scripts/serve_viewer.py --gcs-bucket opencft-runs-853160588996 --campaign git_optics_2560_w0 --host 0.0.0.0 --port 8765
```

### 3. Download Manifest, Check Status, Resume Spot Shards & Fetch Dataset

**Linux / macOS:**

```bash
CAMPAIGN_ID=git_optics_2560_w0
mkdir -p "out/$CAMPAIGN_ID"

# Download campaign manifest directly from GCS
gcloud storage cp "gs://opencft-runs-853160588996/mdo/$CAMPAIGN_ID/manifest.json" "out/$CAMPAIGN_ID/manifest.json"

# Check live Vertex AI job states + GCS shard heartbeats
python MDO/scripts/launch_gcp_mdo.py status --manifest "out/$CAMPAIGN_ID/manifest.json"

# Resume any Spot-preempted shards (completed designs in GCS are skipped automatically)
python MDO/scripts/launch_gcp_mdo.py submit --resume "out/$CAMPAIGN_ID/manifest.json"

# Fetch the complete canonical dataset (results/, episodes/*.npz, previews/, ledger.csv, episodes/manifest.json)
python MDO/scripts/launch_gcp_mdo.py fetch --manifest "out/$CAMPAIGN_ID/manifest.json" --out-dir "out/$CAMPAIGN_ID"
```

**Windows PowerShell:**

```powershell
$CAMPAIGN_ID = "git_optics_2560_w0"
New-Item -ItemType Directory -Force -Path "out\$CAMPAIGN_ID" | Out-Null

# Download campaign manifest directly from GCS
gcloud storage cp "gs://opencft-runs-853160588996/mdo/$CAMPAIGN_ID/manifest.json" "out\$CAMPAIGN_ID\manifest.json"

# Check live Vertex AI job states + GCS shard heartbeats
python MDO/scripts/launch_gcp_mdo.py status --manifest "out\$CAMPAIGN_ID\manifest.json"

# Resume any Spot-preempted shards (completed designs in GCS are skipped automatically)
python MDO/scripts/launch_gcp_mdo.py submit --resume "out\$CAMPAIGN_ID\manifest.json"

# Fetch the complete canonical dataset (results/, episodes/*.npz, previews/, ledger.csv, episodes/manifest.json)
python MDO/scripts/launch_gcp_mdo.py fetch --manifest "out\$CAMPAIGN_ID\manifest.json" --out-dir "out\$CAMPAIGN_ID"
```

### 4. Train Neural Surrogates (`ufno-2d` vs `transolver`) on Fetched Episodes

Works identically on **Linux, macOS, and Windows PowerShell** (replace `<campaign_id>`, e.g. `git_optics_2560_w0`):

```bash
python surrogate-models/scripts/run_shootout.py --dataset out/<campaign_id>/episodes --epochs 60 --device cuda
```

---

## 7. Direct Handoff to `surrogate-models/scripts/run_shootout.py`

Every MDO run automatically writes `episodes/manifest.json` alongside compressed `episodes/episode_<design_id>.npz` files matching the exact `GraphicSurrogateDataset` contract:

- **`grid_inputs` `(11, Nr, Nz)`**: `r_norm`, `z_norm`, `dr_norm`, `dz_norm`, `sdf`, `plasma_mask`, `eps_r`, `br_t`, `bz_t`, `b_mag_t`, `psi_norm`
- **`plasma_mask` `(1, Nr, Nz)`**: binary plasma interior mask
- **`target_fields` `(6, Nr, Nz)`**: `phi_v`, `log10_ne`, `log10_ni`, `te_ev`, `v_ir_kms`, `v_iz_kms`
- **`global_params` `(D,)`**: design parameter vector
- **`target_objectives` `(K,)`**: physical scalar performance & constraint metrics

Launch an apples-to-apples neural surrogate shootout (`ufno-2d` vs `transolver`) directly on any MDO campaign's `episodes/` directory with zero conversion scripts:

```bash
python surrogate-models/scripts/run_shootout.py \
  --dataset MDO/campaigns/git_tier0_v1/episodes \
  --methods ufno-2d transolver \
  --epochs 60 --device cuda \
  --output-json MDO/campaigns/git_tier0_v1/surrogate_shootout.json \
  --output-md MDO/campaigns/git_tier0_v1/surrogate_shootout.md
```

Once a surrogate checkpoint is saved, pass `--surrogate-ckpt <path/to/checkpoint.pt>` to `MDO/scripts/plan_campaign.py --stage active-learning` to drive subsequent Stage 2 optimization waves directly from your trained neural surrogate (with automatic fallback to the built-in pure-NumPy Matérn-3/2 RBF + kNN predictor whenever no standalone vector checkpoint is provided).
