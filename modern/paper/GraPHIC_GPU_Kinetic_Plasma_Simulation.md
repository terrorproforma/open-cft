# GraPHIC: Sub-Nanosecond GPU-Native Kinetic Plasma Simulation for Electric Propulsion

**Author:** Angus Muffatti · **Target Venue:** *Journal of Computational Physics (JCP)* / *Computer Physics Communications (CPC)*  
**LaTeX Source:** [`GraPHIC_GPU_Kinetic_Plasma_Simulation.tex`](./GraPHIC_GPU_Kinetic_Plasma_Simulation.tex) · **BibTeX:** [`references.bib`](./references.bib) (43 verified citations) · **Figures:** [`figures/`](./figures/)

---

## Abstract

Unscaled kinetic particle-in-cell with Monte Carlo collisions (PIC-MCC) simulations across electric propulsion (spanning Hall-effect, cusped-field (CFT/HEMPT), gridded-ion, Penning, magnetic-nozzle, and ionic-liquid electrospray thrusters) face severe Debye-length ($\Delta x \lesssim \lambda_D$) and plasma-frequency ($\omega_{pe}\Delta t \lesssim 0.2$) barriers requiring days to weeks ($40{,}000$–$60{,}000$ CPU core-hours) on clusters, and up to $43.2\,\mathrm{h}$ even on a single NVIDIA H100 in recent explicit GPU ports. This runtime wall has historically forced artificial permittivity or mass scaling, constrained multi-objective design optimization, and blocked the generation of large kinetic datasets needed to train generalist plasma surrogates.

We present **GraPHIC** (*Graph-Captured Plasma Hybrid-Implicit Code*), a unified GPU-native kinetic architecture spanning axisymmetric 2D3V, 2D Cartesian, spectral-azimuthal 3D3V, and hybrid 3D particle–particle/particle–mesh (P3M) topologies. GraPHIC co-designs six core advances:
1. Full-step CUDA graph capture of exact energy-conserving semi-implicit (ECsim) operators with quadratic TSC B-splines and deterministic `int64` charge accumulation;
2. Hybrid multi-SM fused fine-level (`L0`) plus single-block persistent dynamic-shared-memory multigrid ($9.5\times 10^{-16}$ parity);
3. Single-pass native CUDA fused particle super-kernels with mixed-precision FP32 SoA storage over strictly FP64 fields, multi-level excitation/Xe(6s)/Xe²⁺/Xe³⁺ MCC, and radix-hash Coulomb collisions;
4. Asynchronous device telemetry rings (`5×` fewer host syncs);
5. Johansen–Colella cut-cell curved walls, $O(1)$ stretched sheaths, radiation-free Darwin EM, and zero-parameter 3D3V Fourier spokes ($m=0\dots M$);
6. Coupled Bird NTC VHS DSMC neutrals, space-charge-limited SEE, RLC/cathode circuits, view-factor ceramic redeposition, and GPU spatial-hash 3D P3M.

Validated across **nine community and thruster benchmarks** (**`1,436` automated tests**) on NVIDIA H100, A100, and RTX 5090 GPUs, GraPHIC reaches **`0.140–0.954 ns/particle-step`** on 1× H100 (`0.965 ns/p-step` RTX 5090; `1.345 ns/p-step` on 100% full-stack physics) while tightening conservation by orders of magnitude: **$10^{16}\times$ tighter** energy conservation (`1.53e-12` vs. `+7.52e4` at $\Delta x/\lambda_D = 30$); sub-`1%` Turner et al. (2013) Helium RF (`-0.40%` / `-0.82%`); **`39×` faster** than WarpX H100 (`1.10 h` vs. `43.2 h`) and **`55×–458×`** vs. 7-code CPU MPI on Charoy et al. (2019) (`n_i,max` within `-0.08%`); **`418×` per particle-step** vs. a 24-core Intel Core Ultra 9 285K CPU on a `7.39M`-particle `10 µs` Xenon 2D Penning spoke on the LANDMARK cavity (`8.59 min`, `0.140 ns/p-step`); `28.3 min` unscaled 2D-rz SPT-100 LIF validation (`1.81 km/s` MAE); `10.6 min` 3D3V cusp spokes ($\alpha_{\mathrm{eff}} = 1.53\times 10^{-2}$); `1.4 h` full-stack Brandt HEMPT sweeps (**`9.1×–15.7×`** vs. ungraphed ECsim); and **`5.0×–25.5×`** exact matched H100 speedups over 24-core CPU across NSTAR ion optics + CEX Mo erosion (`38.3 s`), an unscaled `30 cm` NSTAR ring-cusp chamber (`97.1 s`), magnetic-nozzle detachment (`7.85 min`, `M_pk = 3.23`, `+5.56°`), and hybrid P3M electrospray fragmentation + ToF (`67.0 s`, `6.61×` Coulomb expansion vs. PM-only). By collapsing unscaled multi-physics kinetic runs from weeks to seconds–minutes at dollars per cloud GPU trajectory, GraPHIC unlocks both orders-of-magnitude faster direct design optimization across electric propulsion and the high-throughput kinetic data factory required to train generalist neural-operator surrogates, learned 3D-to-2D transport closures, and real-time thruster digital twins.

---

## 1. Introduction

Kinetic PIC-MCC simulation is the primary high-fidelity modeling tool for partially magnetized low-temperature plasmas, where non-Maxwellian electron energy distribution functions (EEDFs), magnetic-cusp mirroring, dielectric wall secondary electron emission (SEE), and heavy-species breathing-mode oscillations ($50$–$200\text{ kHz}$) cannot be captured accurately by fluid closures alone (Birdsall & Langdon 1991; Turner et al. 2013; Brandt et al. 2016; Charoy et al. 2019; Villafana et al. 2021).

Explicit electrostatic PIC codes require $\Delta x \lesssim \lambda_D$ and $\omega_{pe}\Delta t \lesssim 0.2$, causing canonical 2D thruster benchmarks (Charoy et al. 2019) to consume 2.5–21 days on CPU clusters (40k–60k core-hours) and even recent single-GPU explicit WarpX electrostatic ports to take 1.8 days (43.2 h) on 1× H100 without self-consistent MCC, Coulomb, DSMC, or dielectric SEE (Marks & Gorodetsky 2025). In cusped-field thruster research specifically, these explicit runtime barriers have historically forced kinetic studies to rely on artificial vacuum-permittivity or heavy-particle mass scaling (Zhao, Liu, Yu, Hu & Wu 2014), self-similarity downscaling (Lewerentz, Kahnfeld, Schulz, Heidemann & Schneider 2022), or analytical and magnetostatic surrogate models tuned to a small number of multi-day PIC design points for multi-objective design optimization (Fahey, Muffatti & Ogawa 2017; Muffatti, Fahey & Ogawa 2017; Yeo, Ogawa, Matthias, Kahnfeld & Schneider 2020; Yeo, Ogawa, Kahnfeld & Schneider 2022).

While Lapenta's Energy-Conserving Semi-Implicit Method (ECsim; Lapenta 2017; Gonzalez-Herrero et al. 2018; Bacchini 2023; Boella et al. 2026) eliminates finite-grid heating to machine precision, accelerating ECsim on GPUs encounters fundamentally different bottlenecks than collisionless local FDTD electromagnetic codes (WarpX, PIConGPU, Entity): moderate 2D grid launch latency, global elliptic linear solves every step, heavy multi-channel collision memory traffic, and 2D geometric/closure idealizations. GraPHIC solves both the bare-metal GPU throughput ceiling and the physical-fidelity gaps in one unified, open-source, **1,436-test** verified platform.

---

## 2. Mathematical Formulation & Multi-Physics Stack

### 2.1 Cylindrical Exact ECsim-MG with Quadratic TSC B-Splines & Exact `int64` Deposition
Particles advance in axisymmetric cylindrical coordinates $(r, z)$ with 3D velocities $(v_r, v_\theta, v_z)$ using quadratic TSC $3\times 3$ B-spline shape functions with exact $r=0$ axis reflection and plasma-wall folding. Fixed-point `int64` atomic charge accumulation guarantees deterministic, architecture-independent discrete charge conservation ($|\Delta Q / Q| < 10^{-14}$). Implicit midpoint velocity pushing ($\theta = 1/2$) yields the symmetric positive-definite (SPD) ECsim field system:
$$(A_{\mathrm{vac}} + M_{\mathrm{imp}}(\mathbf{x}^n, \mathbf{B}))\,\phi^{n+\theta} = \mathbf{b}_{\mathrm{pred}},$$
where $A_{\mathrm{vac}}$ incorporates finite-permittivity ceramic walls ($\varepsilon_r = 9.8$ for Al₂O₃, $4.5$ for BN) and $M_{\mathrm{imp}}$ is the exact magnetically rotated particle mass matrix. For non-normal operators, a matrix-free $W(D^{-1}A)$-Chebyshev right preconditioner grounded in Crouzeix–Palencia numerical-range bounds provides $2.73\times$ wall-time and $4.03\times$ GMRES iteration speedups.

### 2.2 Cut-Cell Embedded Boundaries & Analytic GPU Ray-Cone Wall Impacts
Johansen–Colella cylindrical volume fractions and face apertures with harmonic/parallel dielectric continuity eliminate frustum volume error (`0.00` vs `4.96%–6.3%` staircased) and reduce oblique cone potential $L_2$ error by **$267\times$–$5{,}171\times$** (order `2.05–2.18` vs `0.93`). On the particle side, CUDA-graph-capturable `@wp.func` ray–polyline intersection (`intersect_piecewise_cone_wp`) computes sub-cell hit coordinates $(r_{\mathrm{hit}}, z_{\mathrm{hit}})$ and true inward normals to `< 1e-13`, exact oblique incidence angles for Yamamura sputtering, tilted frustum areas $dA = 2\pi r_{\mathrm{mid}}\sqrt{\Delta r^2 + \Delta z^2}$, and 100% strictly inward Lambertian SEE emission.

### 2.3 Closed-Form $O(1)$ Stretched Wall-Sheath Meshes
Monotonic $\sinh/\tanh$ coordinate maps with exact $O(1)$ analytical inverses (`< 1e-14`) refine radial wall sheaths up to $6.8\times$ at constant $N_r$. Both the cylindrical finite-volume Poisson operator and every GPU particle and auxiliary physics stage (push, deposition, 3-point Lagrange $-\nabla\phi$, spatial DSMC neutrals, SCL-SEE wall charging, fast atomic append, particle resampling, radix-hash Coulomb, local ECDI, ion MCC, and sputtering) operate consistently in stretched coordinates with zero overhead on uniform meshes.

### 2.4 Darwin Magneto-Inductive EM & GPU 3D3V Spectral-Azimuthal Spokes
- **2D3V Darwin EM (`darwin_em.py`):** Radiation-free Ampère $B_\theta$ (`3.45e-16`), cached-LU Grad–Shafranov $A_\theta/\mathbf{B}_{rz}$ ($\nabla\cdot\mathbf{B} = 4.03\times 10^{-16}$), and Faraday $E_\theta = -\partial A_\theta/\partial t$ (`8.45e-16`), updating device fields in-place with 0 graph recaptures.
- **GPU 3D3V Azimuthal PIC (`warp_azimuthal_3d.py`):** Register Chebyshev-recurrence Fourier deposition and gather ($m = 0 \dots M_{\max}$, zero `sin/cos` for $m \ge 2$), batched CUDA-graph-capturable modal cylindrical Poisson + real BLAS GEMM azimuthal transforms (`3.97×–5.01×` faster than `rfft`), singularity-free Cartesian-rotational Boris pushing ($P_\theta < 10^{-13}$), and spontaneous rotating $E\times B$ spokes producing first-principles emergent $\alpha_{\mathrm{eff}} = 1.53\times 10^{-2}$ on H100 with **zero tunable $\alpha$**.

### 2.5 Collisional, Surface & Circuit Stack
- **Multi-level e–Xe & ion–neutral MCC** with SHA-256 provenance (`xe_collision_set_v2`, Xe$^+$/Xe$^{2+}$/Xe$^{3+}$, Xe(6s) metastables).
- **Zero-pass radix-hash Coulomb collisions (`ordering_mode="radix-hash"`):** Folds a low-32-bit hash directly into the 64-bit cell sort key (`1.73×` cusp-peaked speedup, `< 1e-13` conservation).
- **Native `.cu` 2D Bird NTC VHS DSMC (`dsmc_kernels.cu`):** Warp-aggregated `__match_any_sync` counting + 2-level Blelloch scan + shared-memory NTC collisions (`dp = 0.00`, `dKE = 1.95e-16`, `1.46×` faster on 500k neutrals).
- **SCL-limited SEE, local ECDI, RLC/keeper circuit & self-consistent hollow-cathode plume bridge** (`V_coupling = 20.8–24.5 V`, `0.25°` breathing RC phase-lag accuracy across `50–200 kHz`).
- **Axisymmetric view-factor BN/Al₂O₃ sputter redeposition & wall thermal evolution** (view-factor sum `< 7e-16`, reciprocity `4.2e-22`, `0.00` mass-balance error, `15–45%` narrow-channel lifetime extension, `1.4e-14 W` steady thermal balance, Knudsen neutral accommodation).

---

## 3. Bare-Metal GPU Architecture

1. **Full-Step CUDA Graph Capture & Async Telemetry Ring:** Captures the entire timestep (deposit, ECsim-MG solve, push, MCC, Coulomb, SEE, cut-cell walls) with fixed-address device buffers and a monotonic device Philox step counter, slashing launch overhead (`2.75×–3.55×`) and host syncs (`5×` via `DeviceTelemetryRingBuffer`).
2. **Hybrid Multi-SM Fused-`L0` + Single-Block Persistent Shared-Memory MG (`ecsim_mg_kernels.cu`):** Fuses `L0` Black RBGS + residual + restriction and prolong + add + Red (`2.05×` faster `L0`, bit-exact `0.00` V-cycle) while collapsing coarse levels `L1..L_last` ($\le 4{,}096$ nodes, `30.7 KB` dynamic smem) into one persistent 1,024-thread block (`-34.7%` graphed Poisson time, `9.7e-16` parity).
3. **Single-Pass `.cu` Electron Super-Kernel + Mixed-Precision FP32 SoA (`super_particle_kernel.cu`):** Fuses CIC/TSC gather, push, local ECDI, up to 16-level MCC, Xe(6s) metastables, direct/stepwise Xe²⁺/Xe³⁺ ionization, and exact `int64` deposition with operator-split radix-hash Coulomb and FP32 SoA particle storage over strictly FP64 fields (`1.505×` step speedup, `4.55e-7` 100-step `φ` parity, `< 1e-13` charge conservation).
4. **Multi-GPU NCCL/Gloo Scaling (`domain_decomp.py`):** Zero-copy Warp/DLPack `torch.distributed` / `cupy.cuda.nccl` halo exchange, 2-phase packed particle migration, and exact distributed Schur-complement / Additive-Schwarz 2D/3D Poisson (`< 1e-12` across 2/4/8 ranks).

---

## 4. Verification & Community Benchmarks

### 4.1 Benchmark #1: 100,000-Step Energy Conservation & Finite-Grid Heating (H100)

![Figure 1: 100,000-step Energy Conservation on H100](./figures/fig1_energy_conservation.png)

| $\Delta x / \lambda_D$ | Explicit CIC (`T_e,end` / max `\|ΔE/E₀\|`) | Explicit TSC (`T_e,end` / max `\|ΔE/E₀\|`) | Lewis EC + TSC (`T_e,end` / max `\|ΔE/E₀\|`) | **Exact ECsim-MG (`T_e,end` / max `\|ΔE/E₀\|`)** |
| :---: | :---: | :---: | :---: | :---: |
| **5.0** | `8,707.8 eV` (`8.72e+03`) | `2,397.1 eV` (`2.41e+03`) | `1.013 eV` (`2.86e-02`) | **`0.990 eV` (`2.29e-12`)** |
| **15.0** | `40,743.7 eV` (`4.09e+04`) | `11,254.9 eV` (`1.14e+04`) | `0.991 eV` (`3.33e-03`) | **`0.985 eV` (`2.87e-12`)** |
| **30.0** | **`74,669.4 eV` (`7.52e+04`)** | **`28,793.2 eV` (`2.92e+04`)** | **`0.992 eV` (`2.67e-03`)** | **`0.988 eV` (`2.60e-12`)** |

### 4.2 Benchmark #2: Turner et al. (2013) Helium RF-CCP Discharge (H100 Exact Table I)

![Figure 2: Turner et al. (2013) Helium RF-CCP Profiles on H100](./figures/fig2_turner2013_profiles.png)

| Case | Exact Table I Conditions | GraPHIC `n_i(L/2)` | Turner Ref | Rel Dev | Band (`≤ 3%`) | `T_e(L/2)` | `Q` Err | H100 Wall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Case 1** | `30 mTorr, 450 V, N_x=128, 1,280 cyc, 512 ppc` | **`1.399e+14 m⁻³`** | `1.405e+14 m⁻³` | **`-0.40%`** | **PASS** | `9.00 eV` | `0.00 C` | `123.2 s` |
| **Case 2** | `100 mTorr, 200 V, N_x=256, 5,120 cyc, 256 ppc` | **`8.232e+14 m⁻³`** | `8.300e+14 m⁻³` | **`-0.82%`** | **PASS** | `4.68 eV` | `0.00 C` | `932.5 s` |

Full 127-node Case 1 spatial ion density profile vs. Turner et al. (2013) Fig. 7 supplemental dataset: **1.18% RMS relative error** (`+0.31%` at near-wall sheath node).

### 4.3 Stretched-Mesh Sheath Convergence & Full-Stack `1.00 µs` H100 Verification
On H100 (`60 s`), `nr = 51, β = 2.5–3.5` cuts nonlinear cylindrical Poisson–Boltzmann sheath $L_2$ error by **`7.71×–25.56×`** (wall $E_r$ error `4.55% → 0.048%`) and cuts 2D GPU PIC sheath-drop error **`50×`** (`1.2885 V` vs `1.2880 V` ref) at `2.28×` lower runtime than `nr = 201` (`|ΔQ/Q| = 4.42e-15`). Extending stretched cell indexing and exact stretched cylindrical cell volumes across all auxiliary GPU physics stages enabled a full-stack **`1.00 µs` (`500,000` steps, `dt = 2.0 ps`, `β_r = 2.5`)** straight Al₂O₃ Brandt (2016) production run on 1× H100 at **`730.5 st/s`** (`1.369 ms/step`, `1,008 s` wall time, zero overflows/recaptures), reproducing the canonical flat HEMPT internal potential plateau ($\phi_{C1} = 386.6\,\mathrm{V} \approx \phi_{C2} = 386.8\,\mathrm{V} \to \phi_{\mathrm{exit}} = 346.0\,\mathrm{V} \to \phi_{\mathrm{null}} = 133.9\,\mathrm{V}$, $I_a = 6.13 \pm 0.25\,\mathrm{mA}$, $\omega_{pe}\Delta t = 0.151$, global charge residual $2.1\times 10^{-16}$).

---

## 5. Cross-GPU Performance Ablation (`RTX 5090`, `A100`, `H100`) & SOTA Literature Comparison

![Figure 3: 3-GPU Ablation Ladder L0..L9](./figures/fig3_ablation_3gpu.png)

| Rung | Layer (`1.50M–1.67M` particles, `51×205`, `dt = 4 ps`) | RTX 5090 (`st/s` · `ns/p-st`) | A100 40GB (`st/s` · `ns/p-st`) | H100 80GB (`st/s` · `ns/p-st`) |
| :--- | :--- | :---: | :---: | :---: |
| `L0` | Explicit CIC (ungraphed baseline) | `384.6` · `1.728` | `181.8` · `3.657` | `335.8` · `1.979` |
| `L1` | Exact ECsim-MG + TSC (ungraphed) | `64.9` · `9.425` | `27.3` · `22.371` | `49.3` · `12.391` |
| `L2` | + CUDA step graph capture | `180.3` · `3.392` | `97.1` · `6.295` | `135.6` · `4.511` |
| `L3` | + Hybrid fused-L0 / smem CUDA MG | `333.6` · `1.834` | `180.1` · `3.394` | `335.1` · `1.822` |
| `L4` | + Async telemetry ring (`sync=250`) | `328.9` · `1.861` | `189.3` · `3.230` | `338.9` · `1.806` |
| `L5` | + Radix-hash Coulomb shuffle | `370.7` · `1.649` | `208.6` · `2.930` | `364.1` · `1.678` |
| `L6` | + Cut-cell EB walls | `365.3` · `1.638` | `205.1` · `2.916` | `359.4` · `1.663` |
| `L7` | + Darwin EM (full FP64 stack) | `366.7` · `1.630` | `204.8` · `2.921` | `364.3` · `1.641` |
| **`L9`** | **+ Fused TSC + FP32 SoA + Xe\*/Xe²⁺,³⁺ + CutCell** | **`447.9` · `1.353`** (`6.90× L1`) | **`268.1` · `2.258`** (`9.82× L1`) | **`450.6` · `1.345`** (`9.14× L1`) |
| **`L8`** | **+ Fused CUDA super-kernel (CIC/MCC/SEE/DSMC)** | **`631.5` · `0.965`** (`9.73× L1`) | **`428.8` · `1.422`** (`15.71× L1`) | **`637.9` · `0.954`** (`12.94× L1`) |

Compared against Marks & Gorodetsky (2025) (WarpX explicit electrostatic 2D Hall benchmark taking `43.2 h` on 1× H100 for `20 µs` without MCC/Coulomb/DSMC/SEE), GraPHIC integrates `10 µs` of full implicit ECsim + MCC + Coulomb + DSMC + SEE + RLC on 1× H100 in `~1.4 h`, while matching collisionless explicit FDTD throughput (`~1.0 ns/p-step`, Myers et al. 2021) at `L8` (`0.954 ns/p-step`).

---

## 6. Applications: 10 µs Brandt (2016) Campaign (4× H100) & First-Principles 3D3V Spokes (2× H100)

![Figure 4: Stretched Sheath Convergence and 4x H100 10 us Brandt Micro-HEMPT Campaign](./figures/fig4_sheath_and_brandt10us.png)

![Figure 7: 2D Thruster Field Visualizations (Potential, Electron Density, Ion Speed) from 10 us H100 Runs](./figures/fig7_2d_thruster_fields.png)

| Configuration (`2.5M` steps = `10.0 µs`, H100) | Thrust `F` (µN) | `I_d` (mA) | `θ_90` | Peak Erosion (mm/khr) | Peak `z` (mm) | 1 mm Life (hr) | Breathing `f` (mod.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Straight `0°`, Al₂O₃ (`ε_r=9.8`) | `8.96 ± 0.41` | `8.91` | `61.6°` | `0.075` | `2.75` (C1) | `13,355` | `121.3 kHz` (`31.8%`) |
| Converging `-6.1°`, Al₂O₃ | `5.05 ± 0.36` | `5.72` | `62.1°` | `0.078` | `2.75` (C1) | `12,892` | `114.9 kHz` (`59.2%`) |
| Diverging `+8.1°`, Al₂O₃ | `3.88 ± 0.17` | `3.70` | `44.1°` | `0.170` | `12.75` (lip) | `5,888` | `148.4 kHz` (`51.6%`) |
| Diverging `+8.1°`, BN (`ε_r=4.5`) | `4.62 ± 0.28` | `3.85` | `42.6°` | `0.211` | `13.55` (lip) | `4,746` | `128.3 kHz` (`55.4%`) |

Companion `1.0 µs` H100 runs with second-order cut-cell embedded boundaries (`640.8` vs `643.5 st/s`, `0%` speed cost) revealed that conventional staircased meshes under-predict diverging exit-lip Al₂O₃ sputtering by **`~27%`** (`1.689 → 2.326 mm/khr`, `+37.7%`).

### 6.1 SPT-100 Annular Hall Thruster 2D-rz Validation vs. Experimental LIF (1× H100)

![Figure 9: Full-Stack Axisymmetric 2D-rz SPT-100 Annular Hall Thruster vs Experimental LIF](./figures/fig9_spt100_annular_hall.png)

Running the full-stack axisymmetric 2D-rz engine (`120 × 100` mesh, `0.50 mm`, `10.0 µs` = `1,000,000` steps @ `dt = 10 ps` in `28.3 min` on 1× H100 at `633.2 st/s`) on the nominal Fakel SPT-100 operating point (`300 V`, `5.0 mg/s Xe`, `R_in = 35 mm`, `R_out = 50 mm`, `L_ch = 25 mm`, inner & outer BN ceramic walls `ε_r = 4.5`, exact divergence-free `20 mT` radial magnetic lens with Stokes flux error `1.39e-16`) yields:

| Observable (`300 V`, `5.0 mg/s Xe`) | GraPHIC (H100, `10 µs`) | Published Experiment | Notes / Closure |
| :--- | :---: | :---: | :--- |
| Peak centerline `v_iz` (km/s) | **`16.36`** | `17.2` (Hargus & Cappelli 2001) | `-4.9%` vs. plume LIF |
| Centerline `v_iz` at `z = 23 / 25 / 40 mm` | `8.31 / 9.49 / 16.25` | `8.20 / 11.80 / 17.00` | 13-station MAE `1.81 km/s` |
| Thrust `F` exit-flux / `J×B` balance (mN) | `65.14 / 61.71` | `83.0` (`80–85`, Sankovic 1993) | `5.3%` momentum closure |
| Discharge current `I_d` (A) | `3.81` (osc. `3.1–4.7`) | `4.50` (`4.2–4.6`) | Continuity cathode |
| Inner / outer BN wall charge `Q` (nC) | `-19.8 / -24.6` | Symmetric floating | `φ_mean = 245.3 / 254.3 V` |
| Global Gauss / `div(B)` residual | `1.03e-16` / `1.39e-16` | Machine precision | `0` confinement violations |

### 6.2 First-Principles 3D3V Azimuthal-Spoke Campaign: Emergent `α_eff` vs. 2D Local ECDI

![Figure 5: 2x H100 First-Principles 3D3V Azimuthal Spokes and Emergent alpha_eff](./figures/fig5_3d3v_spokes_alpha_eff.png)

![Figure 6: Exact 3D Cartesian Cutaway and End-On Slices of the H100 Cusp Spoke](./figures/fig6_3d_cartesian_spoke.png)

| Magnetic Topology (`40k` steps = `200 ns`, `131k` TSC p, `m=0..4`, `α_prescribed = 0`) | 3D3V `α_eff` (`1/α`) | 2D `α_ECDI` (`1/α`) | Ratio `α_eff / α_ECDI` | Dom. Mode / `\|v_ph\|/v_ExB` | Late `E_θ,rms` | Flux `\|<δn_e δE_θ>/B\|` | CUDA Graph (`cap/recap/run`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cusp (`B₀ = 0.05 T`)** | **`1.53e-02`** (`65.5`) | `3.07e-03` (`325`) | **`4.97×`** (`r = -0.018`) | `m = 1` / `0.357` | **`11.52 kV/m`** | **`8.04e+20 m⁻² s⁻¹`** | `1 / 0 / 40,000` (`62.6 st/s`) |
| **Uniform `B_z` (`0.05 T`)** | **`1.28e-02`** (`78.1`) | `2.06e-03` (`486`) | **`6.22×`** (`r = -0.519`) | `m = 1` / `0.773` | `5.54 kV/m` | `2.05e+20 m⁻² s⁻¹` | `1 / 0 / 40,000` (`64.4 st/s`) |

Starting strictly from roundoff noise (`E_θ,rms ~ 9e-12 V/m`), both discharges spontaneously destabilize into rotating `m = 1` spokes with zero CUDA graph recaptures and machine-precision modal Poisson residuals (`≤ 1.88e-24`; 2-rank distributed Schur parity `≤ 7.82e-15`), landing directly inside the empirical Hall/CFT anomalous mobility band (`0.01–1/16`) and `5–6×` above local 2D ECDI.

### 6.3 Universal Electric-Propulsion Benchmarks Across Five Additional Thruster Families (6× H100, `$2.85` Total)

To demonstrate generality across the full electric-propulsion taxonomy, five additional gold-standard benchmarks were executed in parallel on NVIDIA H100 GPUs (backed by `75` new CPU/CUDA verification tests, bringing the repository total to **`1,436` automated tests**):

| Thruster Family / Benchmark | GraPHIC (1× H100) | 24-Core Core Ultra 9 285K CPU (Matched) | Exact H100 vs. CPU Speedup | Key Validated Physics & Literature Context |
| :--- | :--- | :--- | :--- | :--- |
| **NSTAR GIT Ion Optics + CEX** (Polk 1999; Goebel & Katz 2008) | **`38.3 s`** (`48×322`, `4 µs`, `93k` p) | `10.1 min` (`30.4 ms/st`) | **`15.9×`** (`17.1×` p-st) | `v_iz = 40.61 km/s`, `0.000%` direct imp., `-58.0 V` saddle, `0.0138 mm/khr` Mo (CEX2D: min/pt; `>2–10 h` wear sweeps) |
| **NSTAR Unscaled 30 cm Ring-Cusp Chamber** (Wirz & Katz 2005) | **`97.1 s`** (`60×64`, `10 µs`, `26.5k` p) | `12.6–41.2 min` (`15.1–49.5 ms/st`) | **`7.8×–25.5×`** | True `30 cm`, `div(B) = 6.9e-17`, `I(Xe2+)/I(Xe+) = 0.156`, `F_r = 0.588`, `I_d = 12.39 A` (1-core explicit `~30 d/µs`) |
| **2D Penning Spoke (Xe, 10 µs, LANDMARK cavity)** (Villafana 2021; Powis 2025) | **`8.59 min`** (**`0.140 ns/p-step`**, `7.39M` p) | `59.8 h` (`58.3 ns/p-st`) | **`418×` p-st** (`237×` raw) | `m = 1` @ `42.5 kHz`, `v_s = 3.47 km/s`, `|φ_0| = 50.6 V` (context: Powis 2025 `500 µs` He-4 takes `10 h` on `1× A100` PICASO-G, `82 h` on `4× V100` LTP-PIC) |
| **Magnetic Nozzle Plume & Detachment** (Ahedo & Merino 2010; Takahashi 2019) | **`7.85 min`** (`64×128`, `20 µs`, `40.9k` p) | `1.72 h` (`24.8 ms/st`) | **`13.1×`** | `div(B) = 9.2e-17`, `M_pk = 3.23`, `F_tot = 1.107 F_0`, `Δθ = +5.56°` detachment, `0.0` `Q` err |
| **Electrospray ILIS Hybrid P3M + ToF** (Lozano 2005; Miller & Lozano 2020) | **`67.0 s`** P3M / **`17.8 s`** PM-only (`100 ns`) | `5.63 min` (`27.0 ms/st`, P3M) | **`5.03×`** (spatial-hash) | `E_tip = 1.21e8 V/m`, `I_sp = 2,885 s`, `η_p = 0.865`, **`θ_95 = 20.24°` vs. `3.06°` PM-only (`6.61×` Coulomb proof)** |

![Figure 10: NSTAR 30 cm Gridded Ion Thruster Cross-Sections: Single-Aperture Ion Optics + CEX & Unscaled Ring-Cusp Discharge Chamber](./figures/fig10_nstar_git_cross_sections.png)

![Figure 11: Full Cross-Sections & Validation: LANDMARK 2D Penning Spoke, Magnetic Nozzle Detachment, and Electrospray Split P3M vs. PM-Only + ToF](./figures/fig11_penning_nozzle_electrospray.png)

---

## 7. Scope, Future Horizons & Conclusion

Every algorithmic and physical capability presented in this paper (spanning 100%-physics-identical bare-metal `L9` execution at `1.345 ns/p-step` on H100, sub-nanosecond `L8` at `0.954 ns/p-step` and `9.1×–15.7×` vs. ungraphed ECsim, `39×` vs. WarpX H100 / `55×–458×` vs. 7-code CPU MPI on Charoy in `1.10 h`, `418×` per-particle-step vs. 24-core Core Ultra 9 285K CPU on LANDMARK Penning at `0.140 ns/p-step` in `8.59 min`, `28.3 min` unscaled 2D-rz SPT-100 LIF validation, `10¹⁶×` tighter energy conservation, full-stack stretched-mesh GPU production integration, second-order cut-cell embedded boundaries, 2× H100 first-principles 3D3V azimuthal spokes, and all five additional universal EP benchmarks: NSTAR optics, unscaled 30 cm NSTAR chamber, Penning spoke, magnetic nozzle detachment, and hybrid GPU P3M electrospray) is complete, tested (**`1,436` automated verification tests**), and cloud-reproduced end to end.

More broadly, breaking the weeks-to-minutes kinetic simulation wall unlocks a **high-throughput kinetic data factory** for training **generalist, geometry- and magnetic-topology-conditioned neural-operator / foundation surrogate models** across the electric-propulsion spectrum. This enables millisecond 2D/3D field, erosion, and performance inference on unseen thruster designs, active-learning inverse design, learned 3D-to-2D anomalous transport closures, and real-time spacecraft thruster digital twins alongside kinetic-in-the-loop MDO. All code, SHA-256 cross-section tables, tests, publication cross-section figures, 4K GPU 3D renders, interactive WebGL2 showcase, and cloud benchmark harnesses are openly reproducible at `https://github.com/terrorproforma/GraPHIC`.
