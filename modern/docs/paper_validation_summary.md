# Open-CFT PIC2D/3D3V Publication Validation & Performance Summary

All heavy GPU validation benchmarks below were executed end-to-end on **NVIDIA H100 80GB HBM3**, **NVIDIA A100-SXM4-40GB** (GCP Vertex AI), and **NVIDIA GeForce RTX 5090** (local workstation) against `origin/main` (`a074a062`, **1,307 automated PIC2D tests**).

---

## 1. Community Benchmark #1 — 100,000-Step Energy Conservation & Finite-Grid Heating (`P1`)

- **Script**: `modern/scripts/bench_paper_energy_conservation.py`
- **Hardware**: `NVIDIA H100 80GB HBM3` (`1,981 s`, 12 runs × 100,000 steps = 1.2M steps, $\omega_{pe}\Delta t = 0.2$, $\omega_{pe} t_{\text{end}} = 20{,}000$)
- **Setup**: Quiet-start collisionless cylindrical thermal electron plasma ($T_{e0} = 1.00\text{ eV}$, `8×16` cells, 32 ppc = 4,096 electrons, immobile neutralizing ion background, specular walls) exercising Open-CFT's unmodified solver paths.

| $\Delta x / \lambda_D$ | Explicit CIC (`T_e,end` / `ΔE/E₀`) | Explicit TSC (`T_e,end` / `ΔE/E₀`) | Lewis EC + TSC (`T_e,end` / `ΔE/E₀`) | **Open-CFT Exact ECsim-MG (`T_e,end` / max `\|ΔE/E₀\|`)** |
| :---: | :---: | :---: | :---: | :---: |
| **5.0** | `8,707.8 eV` (`+8.722e+03`) | `2,397.1 eV` (`+2.409e+03`) | `1.013 eV` (`+2.799e-02`) | **`0.990 eV` (`-9.504e-13`, max `2.294e-12`)** |
| **15.0** | `40,743.7 eV` (`+4.088e+04`) | `11,254.9 eV` (`+1.136e+04`) | `0.991 eV` (`+3.331e-03`) | **`0.985 eV` (`+2.868e-12`, max `2.868e-12`)** |
| **30.0** | **`74,669.4 eV` (`+7.524e+04`)** | **`28,793.2 eV` (`+2.919e+04`)** | **`0.992 eV` (`+2.671e-03`)** | **`0.988 eV` (`-1.531e-12`, max `2.597e-12`)** |

**Finding**: Exact ECsim-MG improves 100,000-step total energy conservation over Explicit CIC by **16 orders of magnitude** at $\Delta x / \lambda_D = 30$, eliminating explicit finite-grid heating completely.

---

## 2. Community Benchmark #2 — Turner et al. (2013) Helium RF Capacitive Discharge (`P2`)

- **Reference**: M. M. Turner et al., *Phys. Plasmas* **20**, 013507 (2013), Table I & Figs. 7–8 (DOI: `10.1063/1.4775084`)
- **Script & Cross Sections**: `modern/scripts/bench_paper_turner2013.py`, `modern/src/cft_revival/pic2d/cross_sections_he.py` (Biagi v7.1 e–He `< 0.21%` vs 75,000-pt official Turner dataset; Phelps He⁺–He backward `< 0.15%` + exact Langevin isotropic $\sigma_{\text{iso}} = 7.630\times 10^{-20}/\sqrt{E_{\text{cm}}}$; Turner Sec. II equal ionization sharing + $2m_e/M_{\text{He}}$ elastic recoil)
- **Hardware**: `NVIDIA H100 80GB HBM3` (`1,058 s`, 4.61M total PIC-MCC steps, >5.24 billion collisions)

| Case | Conditions (Exact Table I) | Open-CFT `n_i(L/2)` (m⁻³) | Turner 2013 Ref (m⁻³) | Rel Dev | Band (`≤ 3%`) | `T_e(L/2)` | Balance / `Q` Err | Wall (H100) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Case 1** | `30 mTorr, 450 V, N_x=128, 400 st/cyc, 1,280 cyc, 512 ppc` | **`1.399e+14`** | `1.405e+14` (Fig. 7) | **`-0.40%`** | **PASS** | `9.00 eV` | `0 / 0 / 0.00e+00 C` | `123.2 s` |
| **Case 2** | `100 mTorr, 200 V, N_x=256, 800 st/cyc, 5,120 cyc, 256 ppc` | **`8.232e+14`** | `8.300e+14` (Fig. 8) | **`-0.82%`** | **PASS** | `4.68 eV` | `0 / 0 / 0.00e+00 C` | `932.5 s` |

- Case 1 full 127-node spatial ion density profile vs. exact Turner 2013 Fig. 7 supplemental dataset: **1.18% RMS relative error** (`+0.31%` at near-wall sheath node `ni[1]`).

---

## 3. Standardized 3-GPU Performance Ablation Ladder (`P3` + `T3.1` + `T3.2` + `T3.5`)

- **Workload**: Brandt (2016) diverging micro-HEMPT (`51 × 205`, `1.50M–1.67M` live particles, `dt = 4.0 ps`, `500` warmup / `2,000` measured steps). Full Markdown + LaTeX tables in `modern/docs/paper_ablation_3gpu_table.md` and `modern/docs/paper_ablation_3gpu_table.tex`; cited literature comparison in `modern/docs/paper_perf_literature_table.md`.

| Rung | Optimization / Physics Layer | RTX 5090 (`st/s` · `ns/p-st`) | A100 40GB (`st/s` · `ns/p-st`) | H100 80GB (`st/s` · `ns/p-st`) |
| :--- | :--- | :---: | :---: | :---: |
| `L0` | Explicit CIC (ungraphed baseline) | `384.6` · `1.728` | `181.8` · `3.657` | `335.8` · `1.979` |
| `L1` | Exact ECsim-MG + TSC (ungraphed) | `64.9` · `9.425` | `27.3` · `22.371` | `49.3` · `12.391` |
| `L2` | + CUDA step graph capture | `180.3` · `3.392` | `97.1` · `6.295` | `135.6` · `4.511` |
| `L3` | + T1.1/T3.2 hybrid `.cu` smem MG + fused L0 | `333.6` · `1.834` | `180.1` · `3.394` | `335.1` · `1.822` |
| `L4` | + T1.3 async telemetry ring (`sync=250`) | `328.9` · `1.861` | `189.3` · `3.230` | `338.9` · `1.806` |
| `L5` | + W7 zero-pass radix-hash Coulomb | `370.7` · `1.649` | `208.6` · `2.930` | `364.1` · `1.678` |
| `L6` | + T2.1 cut-cell EB walls | `365.3` · `1.638` | `205.1` · `2.916` | `359.4` · `1.663` |
| `L7` | + T2.3 Darwin EM (full FP64 stack) | `366.7` · `1.630` | `204.8` · `2.921` | `364.3` · `1.641` |
| **`L9`** | **+ T1.2 TSC `.cu` super-kernel + T3.1 FP32 SoA + T3.5 analytic cut-cell GPU walls + Coulomb** | **`459.9` · `1.359`** (`+25.4%`) | **`278.6` · `2.243`** (`+36.1%`) | **`467.6` · `1.337`** (`+28.3%`) |
| **`L8`** | **+ T1.2 `.cu` super-kernel (`ECsim+MCC+SEE+DSMC+CutCell+Darwin`)** | **`631.5` · `0.965`** (`1.04e9 p-st/s`) | **`428.8` · `1.422`** (`7.03e8 p-st/s`) | **`637.9` · `0.954`** (`1.05e9 p-st/s`) |

---

## 4. Stretched-Mesh Wall-Sheath Convergence (`P4` / `T2.2`)

- **Script**: `modern/scripts/bench_paper_sheath_convergence.py` on `NVIDIA H100 80GB HBM3` (`60 s`)
- **Nonlinear Cylindrical Poisson-Boltzmann Sheath** (`R = 2 mm`, `λ_D = 27.1 µm`, `nr = 201` reference):
  - `nr = 51, β = 2.5` (`dr_wall = 16.2 µm`): **`7.71×` lower L2 error**, wall $E_r$ error `4.55% → 0.18%` (beats uniform `nr = 101` at half the cells).
  - `nr = 51, β = 3.5` (`dr_wall = 8.3 µm`): **`25.56×` lower L2 error**, wall $E_r$ error **`0.048%`**.
- **2D Axisymmetric GPU PIC Wall-Sheath Formation** (`65,536` particles, CUDA graph):
  - Sheath drop vs `nr = 201` ref (`1.2880 V`): coarse uniform `1.2614 V` (`-2.07%`) → `β = 2.5`: `1.2835 V` (`-0.35%`) → **`β = 3.5`: `1.2885 V` (`+0.04%`, `50×` tighter)** in **`0.135 s` (`2.28×` faster than `nr = 201`)** with `|ΔQ/Q| = 4.42e-15`.

---

## 5. Tier 3 Bare-Metal & First-Principles Physics Frontier Modules (`T3.1`–`T3.8`)

- **T3.1** (`ae0ace3e`): Mixed-precision FP32 SoA particle storage (`1.505×` step speedup, `4.55e-7` 100-step `phi` parity, `< 1e-13` `int64` charge conservation), operator-split Coulomb compatibility for T1.2 TSC super-kernel, and GPU cut-cell wall hook in `warp_backend.py`.
- **T3.2** (`eb9a915f`): Fused `.cu` fine-level `L0` RBGS+residual+restrict & prolong+add+red (bit-exact `0.00e+00` single V-cycle, `2.05×` L0 pass speedup) + native `.cu` 2D DSMC cell-binning & shared-mem Bird NTC VHS (`dp_rel = 0.00e+00`, `dke_rel = 1.95e-16`, `1.46×` on 500k neutrals).
- **T3.3** (`871d68f0`): Real multi-GPU NCCL/Gloo backend (`torch.distributed` + `cupy.cuda.nccl` over zero-copy Warp/DLPack buffers) + exact distributed 2D/3D Schur-complement & Additive-Schwarz Poisson (`< 1e-12` across 2/4/8 ranks).
- **T3.4** (`1a5d7f68`): GPU 3D3V spectral-azimuthal Fourier-mode PIC engine (`warp_azimuthal_3d.py`, `6.6×` CUDA Graph speedup, `< 3.5e-15` GPU/CPU parity, `< 1e-13` canonical angular momentum, self-consistent rotating $E\times B$ spokes growing to `124–133 V/m` with emergent `alpha_eff = 1.89e-4–2.49e-4` and **zero tunable $\alpha$**).
- **T3.5** (`737b51e5`): Analytic piecewise-cone GPU ray intersection (`< 1e-13`), oblique Yamamura sputtering + `1/cos(α)` frustum areas, 100% inward Lambertian sub-cell SEE (`cut_cell_wall_gpu.py`).
- **T3.6** (`be8e8d8e`): Self-consistent external hollow-cathode plume potential bridge (`cathode_plume.py`, `V_coupling = 20.8–24.5 V`, exact breathing-mode RC phase lag across 50–200 kHz).
- **T3.7** (`413818f6`): Axisymmetric view-factor BN/Al₂O₃ sputter redeposition (`< 1e-15` conservation, `0.00e+00` mass balance, 15–45% narrow-channel lifetime extension), roughness-modulated SEE/sputtering, 1D axial wall thermal solver (`1.4e-14 W` balance), and Knudsen neutral accommodation (`wall_surface_evolution.py`).
- **T3.8** (`614f05ed`): Production `PIC2DConfig` / `Simulation` / `brandt2016_live_runner.py` CLI wiring with 100% backwards-compatible sealed protocol hashes.
