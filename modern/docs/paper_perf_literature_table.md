# Cited SOTA Literature Performance Comparison Table (Open-CFT PIC Paper, Item #3)

> **Rigor & Verification Policy**: Every performance figure, citation, DOI, and arXiv identifier in this table is verified directly from primary peer-reviewed publications or arXiv preprints and mirrored in [`paper_perf_literature.json`](../scripts/paper_perf_literature.json). Metrics not explicitly published in a source are marked `N/R` (*not reported*) rather than estimated or fabricated.

## 1. Published Single-GPU & Cluster PIC / PIC-MCC Benchmarks

| Code | Citation | Dim. | Formulation | Collisions / Physics Stack | Precision | Hardware | Published Performance Metric | Per-GPU `ns / p-step` | Key Caveats vs. Open-CFT Full-Stack |
|---|---|---|---|---|---|---|---|---|---|
| **WarpX** | Myers et al. (2021), *Parallel Comput.* 108, 102833 (`10.1016/j.parco.2021.102833`) | 3D3V | Explicit EM (FDTD/PSATD) | Collisionless laser-plasma | FP64 / FP32 | 1× NVIDIA V100 (Summit) | ~1 ns/particle-advance per V100; ~10¹⁰ p/s weak-scaling peak | **~1.0** | Explicit local FDTD (no global elliptic Poisson solve), collisionless (no MCC, Coulomb, DSMC, SEE, sputtering, or RLC). |
| **WarpX** | Fedeli et al. (2022), *SC22* Gordon Bell Prize (`10.1109/SC41404.2022.00008`) | 3D3V (AMR) | Explicit EM (AMR PSATD/FDTD) | Ionization + QED (no MCC/Coulomb/DSMC) | FP64 / mixed | Frontier MI250X, Perlmutter A100, Summit V100 | ~1.1×10¹³ composite cell+particle updates/s (Frontier full-machine FOM); 1.5–4× AMR savings | N/R | Multi-node composite cell+particle FOM; isolated single-GPU ns/p-step not tabulated; explicit local EM. |
| **Entity (Kokkos)** | Philippov et al. (2025), `arXiv:2511.17710` | 3D3V (curvilinear) | Explicit relativistic EM (FDTD) | Collisionless astrophysics | FP32 / FP64 | 1× A100 / MI250X / Intel Max | ~2 ns/particle-step (3D pusher + current deposition) | **~2.0** | Pusher + deposition only; collisionless explicit local EM, no elliptic Poisson or ECsim mass matrix. |
| **PIConGPU** | Burau et al. (2010), *IEEE TPS* (`10.1109/TPS.2010.2064310`); Bussmann et al. (2013), *SC13* (`10.1145/2503210.2504564`) | 3D3V | Explicit relativistic EM (Yee + Esirkepov) | Collisionless KHI + radiation spectra | Mixed FP32/FP64 | 18,432× NVIDIA K20X (Titan) | 96% weak scaling (1→18,432 GPUs), ~10¹² particles, 7.176 PFLOP/s FP64 + 1.449 PFLOP/s FP32 | N/R | Explicit local FDTD EM; collisionless astrophysics/laser-plasma; single-GPU ns/p-step not reported in SC13 summary. |
| **ECsim / ECsim-CYL / RelSIM** | Lapenta (2017) (`10.1016/j.jcp.2017.01.002`); Gonzalez-Herrero et al. (2019) (`10.1016/j.cpc.2018.10.025`); Bacchini (2023) (`10.3847/1538-4365/acefba`) | 2D3V / 2D-rz / 3D3V | Semi-implicit Energy-Conserving PIC (ECsim) | Collisionless space/astro | FP64 | Multi-core CPU clusters (MPI) | ~3× cost/cycle vs. iPic3D on CPU due to exact mass matrix assembly; unconditionally stable | N/R (CPU) | Foundational CPU-MPI ECsim papers; illustrates exact mass-matrix per-step cost that Open-CFT eliminates via CUDA-graphed hybrid FP32/FP64 MG. |
| **ECsim-OpenACC** | Boella et al. (2026), `arXiv:2603.16624` | 2D3V | Semi-implicit Energy-Conserving EM PIC (ECsim) | Collisionless (CFI; 256×128, 4.72×10⁸ p, 100 steps) | FP64 | NVIDIA V100 / A100 / H100 / GH200 (Leonardo) | 5× speedup & 3× lower energy vs. CPU; moment-gather vs. V100: 3.76× (A100), 8.4× (H100), 12.79× (GH200); mover 1.4× (A100/H100 vs. V100); 70% strong (64 GPUs) / 78% weak (1024 GPUs) | N/R | Direct GPU semi-implicit ECsim baseline (OpenACC), but collisionless EM without MCC, Coulomb, DSMC, or dielectric walls; absolute s/step not in abstract. |
| **WarpX (Hall 2D ES)** | Marks & Gorodetsky (2025), *J. Electr. Propuls.* 4:34 (`10.1007/s44205-025-00133-1`) | 2D3V (axial-azimuthal) | Explicit electrostatic (global Poisson) | Prescribed ionization (Charoy 2019; 500×256, 4×10⁶ steps = 20 μs) | FP64 | 1× NVIDIA H100 / 1× NVIDIA V100 | **1.8 days (43.2 h)** on 1× H100; **3.8 days (91.2 h)** on 1× V100; **36 h** optimized/resampled | N/R* | Closest single-GPU Hall-thruster electrostatic benchmark. *Exact time-averaged particle count over 150→~550 ppc is not published as a scalar; 4×10⁶ steps in 43.2 h = ~25.7 steps/s (~38.9 ms/step) without MCC/Coulomb/DSMC/SEE/ECsim. |
| **LTP-PIC (PPPL)** | Powis, Kaganovich, Tavant et al. (2025), `arXiv:2510.21261` | 2D3V (Penning) | Explicit electrostatic (Hypre Poisson) | PIC-MCC (17-code Landmark spoke benchmark) | FP64 | 4× NVIDIA V100 + 4× Power9 cores | **82 h** wall-clock (328 GPU-hours total; Table II) | N/R | GPU-accelerated PPPL electrostatic PIC-MCC; multi-GPU (4× V100); step/particle product not quoted as scalar. |
| **EDIPIC-2D & 6 codes** | Charoy et al. (2019), *PSST* 28(10):105010 (`10.1088/1361-6595/ab46c5`) | 2D3V (axial-azimuthal) | Explicit electrostatic (global Poisson) | Prescribed ionization (500×256, dt=5 ps, 4×10⁶ steps, 150→550 ppc) | FP64 | Multi-core CPU clusters (MPI) | **2.5–21 days** across 7 codes (mean ~10 days; ~40k–60k CPU core-hours) | N/R (CPU) | Canonical CPU-MPI Hall thruster 2D PIC benchmark (EDIPIC-2D, LPPic, LAPLACE, PPPL, RUB). |
| **EDIPIC-2D & 6 codes** | Villafana et al. (2021), *PSST* 30(7):075002 (`10.1088/1361-6595/ac0a4a`) | 2D3V (radial-azimuthal) | Explicit electrostatic (global Poisson) | e–n MCC + dielectric wall SEE (ECDI + MTSI) | FP64 | Multi-core CPU clusters (MPI) | Hours to multiple days across 7 CPU-MPI codes | N/R (CPU) | Includes dielectric wall sheaths/SEE on CPU clusters (EDIPIC-2D, Taccogna/LAPLACE/LPP/RUB). |
| **1D GPU PIC-MCC** | Mertmann et al. (2011), *CPC* 182(10):2161 (`10.1016/j.cpc.2011.05.012`) | 1D3V | Explicit electrostatic (1D tridiagonal) | e–n MCC (low-temperature discharge) | FP32 / FP64 | 1× NVIDIA CUDA GPU | **15×–20× speedup** vs. single-core CPU via fine-sorting | N/R | Foundational CUDA PIC-MCC fine-sorting paper; 1D geometry without 2D elliptic solver or ECsim/Coulomb/DSMC. |
| **Greifswald 2D-rz PIC-MCC** | Brandt et al. (2016), *Trans. JSASS* 14:Pb_235 (`10.2322/tastj.14.Pb_235`) | 2D-rz (2D3V) | Explicit electrostatic PIC-MCC | e–Xe MCC + Coulomb + Al₂O₃ SEE (micro-HEMPT) | FP64 | CPU (runtime not reported) | 2.4×10⁷ total steps (1.5×10⁶ ignition); wall time N/R | N/R | Exact physical thruster geometry reproduced by Open-CFT; anchors step-count requirement for micro-HEMPT steady state. |

## 2. Methodological Comparison Caveats for Referee Review

1. **Explicit Local EM vs. Global Elliptic / Implicit ECsim**: Codes such as WarpX (Myers 2021; Fedeli 2022), PIConGPU (Bussmann 2013), and Entity (Philippov 2025) achieve `~1–2 ns / particle-step` on collisionless 3D explicit FDTD workloads where the field update is a purely local stencil. By contrast, electrostatic/semi-implicit electric-propulsion PIC requires a **global elliptic Poisson/ECsim linear solve** on every time step (`A_vac + M_imp`), plus per-step implicit predictor deposition and FP64 residual verification.
2. **Collisionless vs. Full Electric-Propulsion Physics Stack**: Open-CFT's standardized ablation workload (`L0`–`L7`) executes **all** coupled plasma-thruster physics in FP64 particle state: multi-level e–Xe MCC, ion–neutral CEX/elastic MCC, self-consistent 2D spatial neutrals + Xe(6s) metastables + VHS DSMC neutral–neutral collisions, Takizuka–Abe/Nanbu e–e and e–i Coulomb collisions (`cycle_steps=5`), multiply-charged Xe⁺/Xe²⁺/Xe³⁺ ionization, finite-permittivity Al₂O₃ dielectric wall backing, space-charge-limited SEE, local ECDI closure, Yamamura wall sputtering, external RLC PPU circuit, and (at `L6`/`L7`) Johansen–Colella cut-cell EB + Darwin magneto-inductive EM.
3. **Timestep Amplification (Physical ns/day)**: Semi-implicit energy-conserving ECsim with quadratic TSC B-splines relaxes both the explicit $\Delta x / \lambda_D$ finite-grid heating limit and the $\omega_{pe}\Delta t$ stability gate, enabling `2–4×` coarser grids and `2–4×` larger time steps than explicit CIC (e.g., $\Delta t = 4\text{--}6\text{ ps}$ vs. $1\text{--}1.5\text{ ps}$), multiplying effective simulated microseconds per wall-clock hour beyond raw per-step `ns / particle-step`.

## 3. Ready-to-Paste LaTeX Table Snippet

```latex
\begin{table*}[t]
\centering
\caption{Comparison of published single-GPU and cluster PIC / PIC-MCC performance benchmarks against Open-CFT. Metrics not explicitly published in the cited source are denoted N/R.}
\label{tab:sota_pic_literature}
\footnotesize
\begin{tabular}{@{}lllllll@{}}
\toprule
Code & Reference & Dim. & Formulation & Collisions / Physics & Hardware & Published Performance \\
\midrule
WarpX & Myers et al.\ (2021) & 3D3V & Explicit EM & Collisionless & 1$\times$ V100 & $\sim 1.0$\,ns/p-step ($\sim 10^{9}$\,p-steps/s/GPU) \\
WarpX & Fedeli et al.\ (2022) & 3D3V (AMR) & Explicit EM & Ioniz.+QED & Frontier MI250X & $\sim 1.1\times 10^{13}$ cell+p updates/s (full machine) \\
Entity & Philippov et al.\ (2025) & 3D3V & Explicit EM & Collisionless & 1$\times$ A100/MI250X & $\sim 2.0$\,ns/p-step (pusher+deposit, Kokkos) \\
PIConGPU & Bussmann et al.\ (2013) & 3D3V & Explicit EM & Collisionless KHI & 18{,}432$\times$ K20X & 96\% weak scaling; 7.18\,PF FP64 + 1.45\,PF FP32 \\
ECsim & Boella et al.\ (2026) & 2D3V & Semi-implicit ECsim & Collisionless CFI & V100/A100/H100/GH200 & 5$\times$ vs.\ CPU; 3.76/8.4/12.8$\times$ gather vs.\ V100 \\
WarpX (Hall) & Marks \& Gorodetsky (2025) & 2D3V & Explicit ES & Prescribed ioniz. & 1$\times$ H100 / V100 & 1.8\,d (H100), 3.8\,d (V100), 36\,h opt.\ (20\,$\mu$s) \\
LTP-PIC & Powis et al.\ (2025) & 2D3V & Explicit ES & PIC-MCC (Penning) & 4$\times$ V100 & 82\,h wall-clock (328\,GPU-h; Landmark) \\
EDIPIC-2D (+6) & Charoy et al.\ (2019) & 2D3V & Explicit ES & Prescribed ioniz. & Multi-core CPU MPI & 2.5--21\,d (mean $\sim 10$\,d, $\sim 40\text{--}60$k core-h) \\
Greifswald PIC & Brandt et al.\ (2016) & 2D-$rz$ & Explicit ES & MCC+Coulomb+SEE & CPU (micro-HEMPT) & $2.4\times 10^{7}$ steps (wall-clock N/R) \\
\bottomrule
\end{tabular}
\end{table*}
```
