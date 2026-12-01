# Open-CFT Multi-GPU Performance Ablation Ladder (Publication Summary)

Merged UTC: `2026-12-01T08:46:44Z` | Reference workload: `brandt_1.4m` (`brandt2016-divergent`, `51x205`, `~1,440,000` particles, `dt = 4.0 ps`, `500` warmup / `2000` measured steps).

## 1. Hardware Matrix

| Column | GPU Name | SM | VRAM (GB) | CUDA | Warp | Git SHA | Hostname |
|---|---|---|---:|---|---|---|---|
| RTX 5090 | `NVIDIA GeForce RTX 5090` | `12.0` | 31.8 | `13.2` | `1.14.0` | `a074a0622ca1` | `DESKTOP-31AD96J` |
| A100 40GB | `NVIDIA A100-SXM4-40GB` | `8.0` | 39.5 | `13.0` | `1.14.0` | `unknown` | `cmle-training-workerpool0-5d392722ff-0-ww8z5` |
| H100 80GB HBM3 | `NVIDIA H100 80GB HBM3` | `9.0` | 79.2 | `13.0` | `1.14.0` | `unknown` | `cmle-training-workerpool0-ae47f66970-0-d8wfm` |

## 2. Side-by-Side Ablation Ladder

| Rung | Layer | RTX 5090 (st/s) | RTX 5090 (ns/p-st) | RTX 5090 (×L0) | A100 40GB (st/s) | A100 40GB (ns/p-st) | A100 40GB (×L0) | H100 80GB HBM3 (st/s) | H100 80GB HBM3 (ns/p-st) | H100 80GB HBM3 (×L0) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L0_explicit_cic` | Explicit CIC (ungraphed) | 384.6 | 1.728 | 1.00× | 181.8 | 3.657 | 1.00× | 335.8 | 1.979 | 1.00× |
| `L1_ecsim_pregraph` | Exact ECsim-MG + TSC (ungraphed) | 64.9 | 9.425 | 0.17× | 27.3 | 22.371 | 0.15× | 49.3 | 12.391 | 0.15× |
| `L2_ecsim_stepgraph` | + CUDA step graph capture | 180.3 | 3.392 | 0.47× | 97.1 | 6.295 | 0.53× | 135.6 | 4.511 | 0.40× |
| `L3` | + Hybrid fused-L0 / smem CUDA MG | 333.6 | 1.834 | 0.87× | 180.1 | 3.394 | 0.99× | 335.1 | 1.822 | 1.00× |
| `L4` | + Async telemetry ring (sync=250) | 328.9 | 1.861 | 0.86× | 189.3 | 3.230 | 1.04× | 338.9 | 1.806 | 1.01× |
| `L5` | + Radix-hash Coulomb shuffle | 370.7 | 1.649 | 0.96× | 208.6 | 2.930 | 1.15× | 364.1 | 1.678 | 1.08× |
| `L6` | + Cut-cell EB walls | 365.3 | 1.638 | 0.95× | 205.1 | 2.916 | 1.13× | 359.4 | 1.663 | 1.07× |
| `L7` | + Darwin EM (full FP64 stack) | 366.7 | 1.630 | 0.95× | 204.8 | 2.921 | 1.13× | 364.3 | 1.641 | 1.09× |
| `L9` | + Fused TSC + FP32 SoA + Xe\*/Xe²⁺,³⁺ + CutCell | 447.9 | 1.353 | 1.16× | 268.1 | 2.258 | 1.47× | 450.6 | 1.345 | 1.34× |
| `L8` | + Fused CUDA super-kernel (CIC/MCC/SEE/DSMC) | 631.5 | 0.965 | 1.64× | 428.8 | 1.422 | 2.36× | 637.9 | 0.954 | 1.90× |

## 3. Publication LaTeX Table

```latex
\begin{table*}[t]
\centering
\caption{Standardized Open-CFT PIC2D performance ablation ladder across GPUs on the Brandt~(2016) micro-HEMPT workload ($N_r \times N_z = 51 \times 205$, $\approx 1.44\times 10^6$ macro-particles, $\Delta t = 4.0\,\mathrm{ps}$).}
\label{tab:ablation_ladder}
\footnotesize
\begin{tabular}{@{}llrrrrrrrrr@{}}
\toprule
\multicolumn{2}{l}{Ablation Rung} & \multicolumn{3}{c}{RTX 5090} & \multicolumn{3}{c}{A100 40GB} & \multicolumn{3}{c}{H100 80GB HBM3} \\
\cmidrule(lr){3-5} \cmidrule(lr){6-8} \cmidrule(lr){9-11}
ID & Layer & st/s & ns/p-st & $\times$L0 & st/s & ns/p-st & $\times$L0 & st/s & ns/p-st & $\times$L0 \\
\midrule
L0 & Explicit CIC (ungraphed) & 384.6 & 1.728 & 1.00$\times$ & 181.8 & 3.657 & 1.00$\times$ & 335.8 & 1.979 & 1.00$\times$ \\
L1 & Exact ECsim-MG + TSC (ungraphed) & 64.9 & 9.425 & 0.17$\times$ & 27.3 & 22.371 & 0.15$\times$ & 49.3 & 12.391 & 0.15$\times$ \\
L2 & + CUDA step graph capture & 180.3 & 3.392 & 0.47$\times$ & 97.1 & 6.295 & 0.53$\times$ & 135.6 & 4.511 & 0.40$\times$ \\
L3 & + Hybrid fused-L0 / smem CUDA MG & 333.6 & 1.834 & 0.87$\times$ & 180.1 & 3.394 & 0.99$\times$ & 335.1 & 1.822 & 1.00$\times$ \\
L4 & + Async telemetry ring (sync=250) & 328.9 & 1.861 & 0.86$\times$ & 189.3 & 3.230 & 1.04$\times$ & 338.9 & 1.806 & 1.01$\times$ \\
L5 & + Radix-hash Coulomb shuffle & 370.7 & 1.649 & 0.96$\times$ & 208.6 & 2.930 & 1.15$\times$ & 364.1 & 1.678 & 1.08$\times$ \\
L6 & + Cut-cell EB walls & 365.3 & 1.638 & 0.95$\times$ & 205.1 & 2.916 & 1.13$\times$ & 359.4 & 1.663 & 1.07$\times$ \\
L7 & + Darwin EM & 366.7 & 1.630 & 0.95$\times$ & 204.8 & 2.921 & 1.13$\times$ & 364.3 & 1.641 & 1.09$\times$ \\
\midrule
L9 & + Fused TSC + FP32 SoA + Xe$^*$/Xe$^{2+,3+}$ + CutCell & 447.9 & 1.353 & 1.16$\times$ & 268.1 & 2.258 & 1.47$\times$ & 450.6 & 1.345 & 1.34$\times$ \\
L8 & + Fused CUDA super-kernel (CIC/MCC/SEE/DSMC) & 631.5 & 0.965 & 1.64$\times$ & 428.8 & 1.422 & 2.36$\times$ & 637.9 & 0.954 & 1.90$\times$ \\
\bottomrule
\end{tabular}
\end{table*}
```
