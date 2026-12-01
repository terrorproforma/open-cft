#!/usr/bin/env python3
"""Generate publication-grade PDF and 300-DPI PNG figures for the GraPHIC PIC paper.

Reads exact cloud H100/A100 and local RTX 5090 JSON outputs from scratch/ and writes
vector PDF + 300-DPI PNG figures to modern/paper/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = REPO_ROOT / "modern" / "paper" / "figures"

# Journal-grade matplotlib rcParams
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] wrote {FIG_DIR / (stem + '.pdf')} and .png")


def make_fig1_energy_conservation() -> None:
    src = REPO_ROOT / "scratch/gcp_paper_bench_wave1_results/p1_energy_100k_h100/p1_energy_100k.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    runs = data["runs"]

    scheme_meta = {
        "explicit_cic": ("Explicit CIC (MC)", "#d55e00", "-", "o"),
        "explicit_tsc": ("Explicit TSC (MC)", "#e69f00", "--", "s"),
        "lewis_ec_tsc": ("Lewis EC + TSC", "#0072b2", "-.", "^"),
        "exact_ecsim_mg": ("Exact ECsim-MG (GraPHIC)", "#009e73", "-", "D"),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel (a): Time history at dx/lambda_D = 30
    for scheme in ("explicit_cic", "explicit_tsc", "lewis_ec_tsc", "exact_ecsim_mg"):
        run = next(r for r in runs if r["scheme"] == scheme and abs(r["dx_over_lambda_d"] - 30.0) < 0.1)
        label, color, ls, _ = scheme_meta[scheme]
        t = np.array([pt["omega_pe_t"] for pt in run["series"]], dtype=float)
        drift = np.array([max(abs(pt["rel_energy_drift"]), 1e-16) for pt in run["series"]], dtype=float)
        mask = t > 0
        ax1.semilogy(t[mask] / 1000.0, drift[mask], label=label, color=color, linestyle=ls, linewidth=1.9)

    ax1.set_xlabel(r"Normalized time $\omega_{pe} t \times 10^{-3}$ (100,000 steps)")
    ax1.set_ylabel(r"Relative total energy drift $|\Delta E(t) / E_0|$")
    ax1.set_title(r"(a) Energy Drift History at $\Delta x / \lambda_D = 30$ (H100)")
    ax1.set_ylim(1e-16, 5e5)
    ax1.annotate(
        r"$10^{16}\times$ tighter" "\n" r"($2.6\times 10^{-12}$ max)",
        xy=(11.0, 3.0e-12),
        xytext=(2.5, 4e-8),
        arrowprops={"arrowstyle": "->", "color": "#009e73", "lw": 1.3},
        fontsize=8.3,
        fontweight="bold",
        color="#007a58",
    )
    ax1.legend(loc="center right", frameon=True, framealpha=0.9)

    # Panel (b): Max |dE/E0| vs dx/lambda_D
    dxs = [5.0, 15.0, 30.0]
    for scheme in ("explicit_cic", "explicit_tsc", "lewis_ec_tsc", "exact_ecsim_mg"):
        label, color, ls, marker = scheme_meta[scheme]
        vals = [
            next(r for r in runs if r["scheme"] == scheme and abs(r["dx_over_lambda_d"] - dx) < 0.1)[
                "max_abs_rel_energy_drift"
            ]
            for dx in dxs
        ]
        ax2.semilogy(dxs, vals, label=label, color=color, linestyle=ls, marker=marker, markersize=6.5, linewidth=1.8)

    ax2.set_xticks(dxs)
    ax2.set_xlabel(r"Grid coarseness $\Delta x / \lambda_D$")
    ax2.set_ylabel(r"Max $|\Delta E / E_0|$ over $10^5$ steps")
    ax2.set_title(r"(b) Scaling Across $\Delta x / \lambda_D \in \{5, 15, 30\}$")
    ax2.set_ylim(1e-14, 5e5)
    ax2.legend(loc="center right", frameon=True, framealpha=0.9)

    fig.tight_layout()
    _save(fig, "fig1_energy_conservation")


def make_fig2_turner2013() -> None:
    src = REPO_ROOT / "scratch/gcp_p2_turner_v2_results/p2_turner2013_v2_full_h100/p2_turner2013_v2.json"
    data = json.loads(src.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    panel_titles = [
        r"(a) Case 1: 30 mTorr, 450 V (1,280 cycles, $-0.40\%$)",
        r"(b) Case 2: 100 mTorr, 200 V (5,120 cycles, $-0.82\%$)",
    ]

    for ax, case_res, title in zip(axes, data["cases"], panel_titles):
        prof = case_res["profiles"]
        x_cm = np.asarray(prof["x_m"], dtype=float) * 100.0
        ni = np.asarray(prof["ni_m3"], dtype=float) / 1e14
        ne = np.asarray(prof["ne_m3"], dtype=float) / 1e14
        ref = case_res["case"]["ref_midplane_density_m3"] / 1e14
        band_lo = case_res["case"]["ref_band_low_m3"] / 1e14
        band_hi = case_res["case"]["ref_band_high_m3"] / 1e14

        ax.plot(x_cm, ni, color="#0072b2", lw=2.0, label=r"GraPHIC $n_i(x)$")
        ax.plot(x_cm, ne, color="#d55e00", lw=1.6, ls="--", label=r"GraPHIC $n_e(x)$")
        ax.axhspan(band_lo, band_hi, xmin=0.35, xmax=0.65, color="#009e73", alpha=0.22, label=r"Turner (2013) $\pm 3\%$ band")
        ax.plot([3.35], [ref], marker="*", markersize=9.5, color="#007a58", linestyle="None", label=f"Turner ref ({ref:.2f}e14)")

        ax.set_xlabel("Axial position $x$ (cm)")
        ax.set_ylabel(r"Phase-averaged density ($\times 10^{14}\;\mathrm{m}^{-3}$)")
        ax.set_title(title)
        ax.set_xlim(0.0, 6.7)
        ax.set_ylim(0.0, max(ni.max(), band_hi) * 1.18)
        ax.legend(loc="lower center", frameon=True, framealpha=0.92, fontsize=7.8)

    fig.tight_layout()
    _save(fig, "fig2_turner2013_profiles")


def make_fig3_ablation_3gpu() -> None:
    src = REPO_ROOT / "scratch/paper_ablation_3gpu_merged.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    rungs = data["rungs"]
    short_ids = [r["short_id"] for r in rungs]
    gpu_styles = [
        ("RTX 5090", "#0072b2", "o"),
        ("A100 40GB", "#e69f00", "s"),
        ("H100 80GB HBM3", "#009e73", "D"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.2))
    x = np.arange(len(short_ids))

    # Panel (a): ns / particle-step (log scale)
    for label, color, marker in gpu_styles:
        ns_vals = [r["per_gpu"][label]["ns_per_particle_step"] for r in rungs]
        ax1.semilogy(x, ns_vals, label=label, color=color, marker=marker, markersize=6.0, lw=1.9)

    ax1.axhline(1.0, color="#b42318", ls=":", lw=1.4, label="1.0 ns/p-step barrier")
    ax1.axvline(7.5, color="#666666", ls="--", lw=1.0, alpha=0.6)
    ax1.text(7.65, 5.2, "Fused CUDA /\nFP32 SoA", fontsize=7.8, color="#444444")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_ids)
    ax1.set_xlabel("Optimization & Physics Ablation Rung")
    ax1.set_ylabel("Latency per particle-step (ns / p-step)")
    ax1.set_title("(a) 3-GPU Latency Ladder (1.50M–1.67M Particles)")
    ax1.set_ylim(0.7, 30.0)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel (b): Speedup vs L1 (ungraphed Exact ECsim-MG + TSC)
    w = 0.26
    for idx, (label, color, _) in enumerate(gpu_styles):
        l1_sps = rungs[1]["per_gpu"][label]["steps_per_sec"]
        speedups = [r["per_gpu"][label]["steps_per_sec"] / l1_sps for r in rungs[1:]]
        ax2.bar(np.arange(len(rungs) - 1) + (idx - 1) * w, speedups, width=w, color=color, label=label, alpha=0.9)

    ax2.set_xticks(np.arange(len(rungs) - 1))
    ax2.set_xticklabels(short_ids[1:])
    ax2.set_xlabel("ECsim Ablation Rung (Baseline L1 = 1.0x)")
    ax2.set_ylabel("Speedup over Ungraphed ECsim-MG (×)")
    ax2.set_title("(b) Cumulative Speedup vs. Ungraphed ECsim-MG (L1)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    _save(fig, "fig3_ablation_3gpu")


def make_fig4_sheath_and_brandt() -> None:
    p4_src = REPO_ROOT / "scratch/gcp_p4_sheath_conv_results/p4_sheath_conv_h100/p4_sheath_conv_h100.json"
    b10_src = REPO_ROOT / "scratch/gcp_sota_10us_analysis.json"
    p4 = json.loads(p4_src.read_text(encoding="utf-8"))
    b10 = json.loads(b10_src.read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.1))

    # Panel (a): Stretched-mesh sheath L2 error & wall E_r error
    pb_rows = [r for r in p4["poisson_boltzmann_sheath"]["rows"] if r["case"] != "fine_uniform_ref"]
    labels = ["Uniform\nnr=51", "Stretched\nnr=51, β=2.5", "Stretched\nnr=51, β=3.5", "Uniform\nnr=101"]
    order = ["coarse_uniform", "stretched_beta_2.5", "stretched_beta_3.5", "medium_uniform"]
    row_map = {r["case"]: r for r in pb_rows}
    l2_mv = [row_map[k]["sheath_l2_err_v"] * 1000.0 for k in order]
    er_pct = [row_map[k]["wall_efield_rel_err_pct"] for k in order]
    xpos = np.arange(len(labels))

    bars = ax1.bar(xpos - 0.18, l2_mv, width=0.35, color="#0072b2", label="Sheath L2 Error (mV)")
    ax1.set_yscale("log")
    ax1.set_ylim(4.0, 480.0)
    ax1.set_ylabel("Sheath Potential L2 Error (mV)", color="#0072b2")
    ax1.set_xticks(xpos)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_title("(a) Stretched-Mesh Sheath Convergence (H100)")
    for b, val in zip(bars, l2_mv):
        ax1.text(b.get_x() + b.get_width() / 2, val * 1.15, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5, color="#005082")

    ax1b = ax1.twinx()
    ax1b.spines["top"].set_visible(False)
    ax1b.grid(False)
    bars2 = ax1b.bar(xpos + 0.18, er_pct, width=0.35, color="#d55e00", alpha=0.88, label=r"Wall $E_r$ Error (%)")
    ax1b.set_yscale("log")
    ax1b.set_ylim(0.025, 13.0)
    ax1b.set_ylabel(r"Wall Electric Field $E_r$ Error (%)", color="#d55e00")
    for b, val in zip(bars2, er_pct):
        ax1b.text(b.get_x() + b.get_width() / 2, val * 1.15, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.5, color="#9e4300")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.9, fontsize=7.6)

    # Panel (b): Brandt 2016 4x H100 10 us geometry/ceramic Pareto (divergence vs thrust, sized by lifetime)
    case_labels = {
        "sota_straight_10us": ("Straight 0° Al₂O₃", "#0072b2", "o"),
        "sota_converging_10us": ("Converging -6.1° Al₂O₃", "#e69f00", "s"),
        "sota_diverging_10us": ("Diverging +8.1° Al₂O₃", "#d55e00", "^"),
        "sota_diverging_bn_10us": ("Diverging +8.1° BN", "#009e73", "D"),
    }
    for c in b10["cases"]:
        cid = c["case_id"]
        ss = c["steady_state"]
        bm = c["breathing_mode"]["i_anode_ma"]
        lbl, col, mk = case_labels[cid]
        ax2.scatter(
            ss["div90_deg"],
            ss["thrust_un"],
            s=max(70, ss["lifetime_hr"] / 65.0),
            color=col,
            marker=mk,
            edgecolors="#111111",
            linewidths=0.9,
            zorder=4,
            label=f"{lbl} ({ss['lifetime_hr']:,.0f} hr, {bm['dominant_freq_khz']:.0f} kHz)",
        )
        if cid == "sota_converging_10us":
            tx, ty = ss["div90_deg"] - 4.8, ss["thrust_un"] - 0.95
        elif cid == "sota_straight_10us":
            tx, ty = ss["div90_deg"] - 3.6, ss["thrust_un"] + 0.55
        elif cid == "sota_diverging_10us":
            tx, ty = ss["div90_deg"] + 1.4, ss["thrust_un"] - 0.45
        else:
            tx, ty = ss["div90_deg"] + 1.4, ss["thrust_un"] + 0.35
        ax2.annotate(
            f"{ss['thrust_un']:.2f} µN\n{ss['div90_deg']:.1f}°",
            xy=(ss["div90_deg"], ss["thrust_un"]),
            xytext=(tx, ty),
            fontsize=7.6,
            color=col,
            fontweight="bold",
        )

    ax2.set_xlabel(r"90% Ion Beam Divergence Half-Angle $\theta_{90}$ (deg)")
    ax2.set_ylabel(r"Steady-State Thrust $F$ ($\mu$N)")
    ax2.set_title(r"(b) Brandt (2016) 4× H100 10 $\mu$s Sweep (2.5M Steps Each)")
    ax2.set_xlim(39.0, 68.0)
    ax2.set_ylim(2.8, 11.2)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4, markerscale=0.65)

    fig.tight_layout()
    _save(fig, "fig4_sheath_and_brandt10us")


def make_fig5_3d3v_spokes() -> None:
    cusp_j = REPO_ROOT / "scratch/gcp_e3_3d3v_spokes_results/e3_3d3v_spokes_cusp_h100/e3_cusp.json"
    unif_j = REPO_ROOT / "scratch/gcp_e3_3d3v_spokes_results/e3_3d3v_spokes_uniform_h100/e3_uniform.json"
    cusp_n = REPO_ROOT / "scratch/gcp_e3_3d3v_spokes_results/e3_3d3v_spokes_cusp_h100/e3_cusp_snapshot.npz"
    if not (cusp_j.exists() and unif_j.exists() and cusp_n.exists()):
        print("[fig] skipping fig5_3d3v_spokes_alpha_eff (missing E3 H100 outputs)")
        return

    dc = json.loads(cusp_j.read_text(encoding="utf-8"))
    du = json.loads(unif_j.read_text(encoding="utf-8"))
    zc = np.load(cusp_n)

    hc = dc["history"]
    hu = du["history"]
    tc = np.array([h["time_ns"] for h in hc], dtype=float)
    tu = np.array([h["time_ns"] for h in hu], dtype=float)

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(12.2, 3.85), gridspec_kw={"width_ratios": [1.05, 1.15, 1.05]}
    )

    # Panel (a): Modal electrostatic energy W_m(t) growth (Cusp m=0..4 + Uniform W_{m>=1})
    mode_colors = ["#222222", "#d55e00", "#0072b2", "#009e73", "#cc79a7"]
    for m in range(5):
        wm = np.array([max(float(h["mode_energies_j"][m]), 1e-42) for h in hc], dtype=float)
        lw = 2.0 if m in (0, 1) else 1.25
        ax1.semilogy(tc, wm, color=mode_colors[m], lw=lw, label=f"Cusp $m={m}$")
    w_unif_az = np.array(
        [max(sum(float(x) for x in h["mode_energies_j"][1:]), 1e-42) for h in hu], dtype=float
    )
    ax1.semilogy(tu, w_unif_az, color="#e69f00", lw=1.6, ls="--", label=r"Unif. $W_{m\geq 1}$")
    ax1.set_xlabel("Time $t$ (ns) [40,000 H100 steps]")
    ax1.set_ylabel(r"Modal electrostatic energy $W_m$ (J)")
    ax1.set_title("(a) Spontaneous Spoke Growth ($m=0\\dots 4$)")
    ax1.set_xlim(0.0, 200.0)
    ax1.set_ylim(5e-11, 6e-8)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, ncol=2, fontsize=7.0)

    # Panel (b): 2D (z, r) map of saturated E_theta_rms in Cusp B with B-field lines
    r_mm = np.asarray(zc["r_m"], dtype=float) * 1e3
    z_mm = np.asarray(zc["z_m"], dtype=float) * 1e3
    e_th_kv = np.asarray(zc["e_theta_rms_rz"], dtype=float) * 1e-3  # shape (nr, nz)
    br = np.asarray(zc["b_r_t"], dtype=float)
    bz = np.asarray(zc["b_z_t"], dtype=float)
    Z, R = np.meshgrid(z_mm, r_mm)
    im = ax2.pcolormesh(Z, R, e_th_kv, shading="auto", cmap="inferno", vmin=0.0, vmax=np.percentile(e_th_kv, 98.5))
    cbar = fig.colorbar(im, ax=ax2, pad=0.02, fraction=0.048)
    cbar.set_label(r"$E_{\theta,\mathrm{rms}}$ (kV/m)", fontsize=8.2)
    cbar.ax.tick_params(labelsize=7.5)
    # Overlay cusp magnetic field streamlines
    ax2.streamplot(
        z_mm, r_mm, bz, br, color="#e6f2ff", linewidth=0.75, density=0.9, arrowsize=0.65
    )
    ax2.set_xlabel("Axial position $z$ (mm)")
    ax2.set_ylabel("Radial position $r$ (mm)")
    ax2.set_title(r"(b) Cusp $E_{\theta,\mathrm{rms}}(r,z)$ & $\mathbf{B}$-Lines")
    ax2.set_xlim(z_mm[0], z_mm[-1])
    ax2.set_ylim(r_mm[0], r_mm[-1])
    ax2.grid(False)

    # Panel (c): Emergent 3D3V alpha_eff(t) vs 2D local ECDI alpha_ecdi(t)
    ae_c = np.array([max(float(h["alpha_eff_mean"]), 1e-6) for h in hc], dtype=float)
    ac_c = np.array([max(float(h["alpha_ecdi_mean"]), 1e-6) for h in hc], dtype=float)
    ae_u = np.array([max(float(h["alpha_eff_mean"]), 1e-6) for h in hu], dtype=float)
    ac_u = np.array([max(float(h["alpha_ecdi_mean"]), 1e-6) for h in hu], dtype=float)
    # Skip step 1 transient (t=0.005 ns) where alpha_eff starts at 1e-16
    mc = tc >= 1.0
    mu = tu >= 1.0
    ax3.axhspan(0.01, 0.0625, color="#009e73", alpha=0.12, label=r"Hall/CFT band ($\alpha=0.01$–$1/16$)")
    ax3.semilogy(tc[mc], ae_c[mc], color="#d55e00", lw=2.0, label=r"Cusp 3D3V $\alpha_{\mathrm{eff}}$ ($1.53\times 10^{-2}$)")
    ax3.semilogy(tu[mu], ae_u[mu], color="#0072b2", lw=1.8, label=r"Unif. 3D3V $\alpha_{\mathrm{eff}}$ ($1.28\times 10^{-2}$)")
    ax3.semilogy(tc[mc], ac_c[mc], color="#d55e00", lw=1.4, ls="--", label=r"Cusp 2D ECDI ($3.07\times 10^{-3}$)")
    ax3.semilogy(tu[mu], ac_u[mu], color="#0072b2", lw=1.4, ls=":", label=r"Unif. 2D ECDI ($2.06\times 10^{-3}$)")
    ax3.set_xlabel("Time $t$ (ns)")
    ax3.set_ylabel(r"Effective mobility coeff. $\alpha = \nu_{\mathrm{an}}/\omega_{ce}$")
    ax3.set_title(r"(c) Emergent $\alpha_{\mathrm{eff}}$ vs. 2D Local ECDI")
    ax3.set_xlim(0.0, 200.0)
    ax3.set_ylim(5e-4, 2.5e-1)
    ax3.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.9)

    fig.tight_layout()
    _save(fig, "fig5_3d3v_spokes_alpha_eff")


def make_fig6_3d_cartesian_spoke() -> None:
    cusp_n = REPO_ROOT / "scratch/gcp_e3_3d3v_spokes_results/e3_3d3v_spokes_cusp_h100/e3_cusp_snapshot.npz"
    if not cusp_n.exists():
        print("[fig] skipping fig6_3d_cartesian_spoke (missing H100 cusp snapshot)")
        return

    from matplotlib import cm
    from matplotlib.colors import Normalize
    from scipy.interpolate import RegularGridInterpolator

    zc = np.load(cusp_n)
    r_mm = np.asarray(zc["r_m"], dtype=float) * 1e3
    z_mm = np.asarray(zc["z_m"], dtype=float) * 1e3
    phi_c = np.asarray(zc["phi_cos"], dtype=float)  # (nm, nr, nz)
    phi_s = np.asarray(zc["phi_sin"], dtype=float)
    nm = phi_c.shape[0]
    rmax = float(r_mm[-1])
    zmax = float(z_mm[-1])

    # Build smooth interpolators for m=1..M_max non-axisymmetric spoke potential
    ic = [RegularGridInterpolator((r_mm, z_mm), phi_c[m], bounds_error=False, fill_value=0.0) for m in range(1, nm)]
    is_ = [RegularGridInterpolator((r_mm, z_mm), phi_s[m], bounds_error=False, fill_value=0.0) for m in range(1, nm)]

    def eval_dphi(r_arr: np.ndarray, th_arr: np.ndarray, z_arr: np.ndarray) -> np.ndarray:
        pts = np.stack([np.clip(r_arr, 0.0, rmax), np.clip(z_arr, 0.0, zmax)], axis=-1)
        out = np.zeros_like(r_arr, dtype=float)
        for idx, m in enumerate(range(1, nm)):
            out += ic[idx](pts) * np.cos(m * th_arr) + is_[idx](pts) * np.sin(m * th_arr)
        return out

    vmin, vmax = -20.0, 20.0
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = cm.coolwarm

    fig = plt.figure(figsize=(12.4, 4.15))

    # Explicit non-overlapping axes layout for crisp alignment between 3D and 2D panels
    ax3d = fig.add_axes([0.00, 0.20, 0.37, 0.72], projection="3d", computed_zorder=False)
    ax3d.set_facecolor("none")

    # Draw in strict back-to-front order (computed_zorder=False eliminates matplotlib painter artifacts!)
    # Camera is at elev=22, azim=-52 -> viewing direction looks from (+z, -x, +y) toward origin.
    # For cylinder along z (x_plot=z, y_plot=x, z_plot=y), front-facing theta is near [-0.78*pi, +0.22*pi].
    r_surf = rmax  # exact physical bore radius r = 4.0 mm (zero gap to wireframe rings)
    z_cyl = np.linspace(0.25, zmax - 0.25, 80)

    # Exact camera-facing hemisphere for elev=22 deg, azim=-52 deg:
    # Camera vector in (x_plot=z, y_plot=x, z_plot=y) is (cos22*cos(-52), cos22*sin(-52), sin22) = (+0.57, -0.73, +0.37)
    # -> center of visible cylinder face in (x, y) is theta_cam = atan2(+0.37, -0.73) = +0.85*pi!
    # -> exact visible front silhouette is [theta_cam - pi/2, theta_cam + pi/2] = [0.35*pi, 1.35*pi]
    th_lo, th_hi = 0.35 * np.pi, 1.35 * np.pi
    th_back = np.linspace(th_hi, th_lo + 2.0 * np.pi, 72)
    TH_b, Z_b = np.meshgrid(th_back, z_cyl)
    R_b = np.full_like(TH_b, r_surf)
    ax3d.plot_surface(
        Z_b, R_b * np.cos(TH_b), R_b * np.sin(TH_b),
        facecolors=cmap(norm(eval_dphi(R_b, TH_b, Z_b))),
        rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False, zorder=1,
    )

    # 2) Front half of cylindrical shell (drawn second, zorder=2)
    th_front = np.linspace(th_lo, th_hi, 72)
    TH_f, Z_f = np.meshgrid(th_front, z_cyl)
    R_f = np.full_like(TH_f, r_surf)
    ax3d.plot_surface(
        Z_f, R_f * np.cos(TH_f), R_f * np.sin(TH_f),
        facecolors=cmap(norm(eval_dphi(R_f, TH_f, Z_f))),
        rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False, zorder=2,
    )

    # 3) Exit-end circular disk slice at z = 7.75 mm (exact match at r = rmax, drawn cleanly on top, zorder=4)
    r_cap = np.linspace(0.0, r_surf, 44)
    th_cap = np.linspace(0.0, 2.0 * np.pi, 128)
    R_e, TH_e = np.meshgrid(r_cap, th_cap)
    Z_e = np.full_like(R_e, zmax - 0.25)
    ax3d.plot_surface(
        Z_e, R_e * np.cos(TH_e), R_e * np.sin(TH_e),
        facecolors=cmap(norm(eval_dphi(R_e, TH_e, Z_e))),
        rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False, zorder=4,
    )

    # 4) Exact bore-radius rings (front arcs matching exact cylinder silhouette + full exit rim)
    th_full = np.linspace(0.0, 2.0 * np.pi, 160)
    th_vis = np.linspace(th_lo, th_hi, 100)
    ax3d.plot(np.full_like(th_vis, 0.25), r_surf * np.cos(th_vis), r_surf * np.sin(th_vis),
              color="#222222", lw=1.3, ls="-", zorder=6)
    ax3d.plot(np.full_like(th_vis, 4.0), r_surf * np.cos(th_vis), r_surf * np.sin(th_vis),
              color="#111111", lw=2.2, ls="--", zorder=6)
    ax3d.plot(np.full_like(th_full, zmax - 0.25), r_surf * np.cos(th_full), r_surf * np.sin(th_full),
              color="#111111", lw=1.6, ls="-", zorder=6)
    ax3d.text2D(0.49, 0.90, "Cusp ($z=4$ mm)", transform=ax3d.transAxes,
                fontsize=7.8, fontweight="bold", color="#111111", ha="center")

    ax3d.set_xlabel("$z$ (mm)", labelpad=3, fontsize=8.3)
    ax3d.set_ylabel("$x$ (mm)", labelpad=3, fontsize=8.3)
    ax3d.set_zlabel("$y$ (mm)", labelpad=1, fontsize=8.3)
    ax3d.set_xlim(0.0, zmax)
    ax3d.set_ylim(-4.2, 4.2)
    ax3d.set_zlim(-4.2, 4.2)
    ax3d.set_yticks([-4, 0, 4])
    ax3d.set_zticks([-4, 0, 4])
    ax3d.set_box_aspect((1.72, 1.0, 1.0))
    ax3d.view_init(elev=22, azim=-52)
    ax3d.tick_params(labelsize=7.2, pad=0.5)
    ax3d.xaxis.pane.fill = False
    ax3d.yaxis.pane.fill = False
    ax3d.zaxis.pane.fill = False
    fig.text(0.185, 0.915, r"(a) 3D Cartesian Volume $\delta\phi(x,y,z)$ ($t=200\,$ns)",
             ha="center", va="bottom", fontsize=9.8, fontweight="bold")

    # Panels (b)-(d): End-on Cartesian (x, y) slices at z = 2.0, 4.0, 6.0 mm
    xg = np.linspace(-rmax, rmax, 180)
    yg = np.linspace(-rmax, rmax, 180)
    XG, YG = np.meshgrid(xg, yg)
    RG = np.hypot(XG, YG)
    THG = np.arctan2(YG, XG)
    mask_out = RG > rmax

    slices = [
        (2.0, "(b) Upstream ($z=2.0$ mm)"),
        (4.0, "(c) Cusp Plane ($z=4.0$ mm)"),
        (6.0, "(d) Downstream ($z=6.0$ mm)"),
    ]
    x_starts = [0.415, 0.610, 0.805]
    for idx, (z0, title) in enumerate(slices):
        ax = fig.add_axes([x_starts[idx], 0.26, 0.18, 0.62])
        vals = eval_dphi(RG, THG, np.full_like(RG, z0))
        vals = np.ma.masked_where(mask_out, vals)
        ax.pcolormesh(XG, YG, vals, shading="auto", cmap=cmap, norm=norm)
        ax.contour(XG, YG, vals, levels=[0.0], colors="#222222", linewidths=0.7, linestyles="--", alpha=0.65)
        circ = plt.Circle((0.0, 0.0), rmax, fill=False, edgecolor="#111111", lw=1.3)
        ax.add_patch(circ)
        ax.set_aspect("equal", "box")
        ax.set_xlim(-4.25, 4.25)
        ax.set_ylim(-4.25, 4.25)
        ax.set_xticks([-4, -2, 0, 2, 4])
        ax.set_yticks([-4, -2, 0, 2, 4])
        ax.set_xlabel("$x$ (mm)", fontsize=8.5)
        if idx == 0:
            ax.set_ylabel("$y$ (mm)", fontsize=8.5)
        else:
            ax.set_yticklabels([])
        ax.set_title(title, fontsize=9.4, pad=7)
        ax.grid(False)
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)

    cax = fig.add_axes([0.14, 0.11, 0.74, 0.042])
    cbar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cbar.set_label(r"Non-Axisymmetric Spoke Potential $\delta\phi(x,y,z) = \sum_{m=1}^{4}\left[\phi_m^{\cos}\cos(m\theta)+\phi_m^{\sin}\sin(m\theta)\right]$ (V)", fontsize=8.8)
    cbar.ax.tick_params(labelsize=8.0)

    _save(fig, "fig6_3d_cartesian_spoke")


def make_fig7_2d_thruster_fields() -> None:
    """2D full-cross-section (mirrored r in [-5.1, +5.1] mm) thruster field maps from 10 us H100 runs."""
    straight_p = REPO_ROOT / "scratch/gcp_sota_10us_results/sota_straight_10us/latest_snapshot.json"
    diverg_p = REPO_ROOT / "scratch/gcp_sota_10us_results/sota_diverging_10us/latest_snapshot.json"
    if not (straight_p.exists() and diverg_p.exists()):
        print("[fig] skipping fig7_2d_thruster_fields (missing 10 us H100 snapshots)")
        return

    snaps = [
        ("Straight $0^\\circ$ Al$_2$O$_3$", json.loads(straight_p.read_text(encoding="utf-8"))),
        ("Diverging $+8.1^\\circ$ Al$_2$O$_3$", json.loads(diverg_p.read_text(encoding="utf-8"))),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 5.2), sharex=True, sharey=True)

    def mirror(arr: np.ndarray) -> np.ndarray:
        # arr shape (nr, nz) with r[0] == 0 -> mirrored (-r[-1..1], 0, r[1..])
        return np.vstack([arr[:0:-1, :], arr])

    col_specs = [
        ("phi_v", r"Plasma Potential $\phi(r,z)$ (V)", "turbo", 0.0, 420.0, False),
        ("n_e_m3", r"Electron Density $\log_{10} n_e$ ($\mathrm{m}^{-3}$)", "inferno", 15.0, 18.2, True),
        ("ion_speed_kms", r"Ion Exhaust Speed $|v_i|$ (km/s)", "viridis", 0.0, 26.0, False),
    ]

    for row_idx, (row_title, snap) in enumerate(snaps):
        geom = snap["geometry"]
        r_pos = np.asarray(geom["r_mm"], dtype=float)
        z_mm = np.asarray(geom["z_mm"], dtype=float)
        r_full = np.concatenate([-r_pos[:0:-1], r_pos])
        Z, R = np.meshgrid(z_mm, r_full)

        pmask = np.asarray(geom["plasma_mask"], dtype=float) > 0.5
        pmask_full = mirror(pmask.astype(float)) > 0.5
        psi_full = mirror(np.asarray(snap["fields"]["psi"], dtype=float))

        # Ceramic wall polygon (upper + mirrored lower)
        z_exit = float(geom["z_exit_mm"])
        z_cone = float(geom["cone_start_z_mm"])
        r_bore = float(geom["bore_r_mm"])
        r_exit = float(geom["exit_r_mm"])
        r_outer = float(r_pos[-1])

        psi_pos = np.abs(psi_full)
        psi_max = float(np.percentile(psi_pos[pmask_full], 96))
        psi_levels = np.linspace(0.04 * psi_max, 0.95 * psi_max, 9)

        for col_idx, (fkey, ctitle, cmap_name, vmin, vmax, is_log) in enumerate(col_specs):
            ax = axes[row_idx, col_idx]
            raw = np.asarray(snap["fields"][fkey], dtype=float)
            val = mirror(raw)
            if is_log:
                val = np.log10(np.maximum(val, 1.0e13))
            # Mask ceramic/body solid region for density and ion speed; keep potential visible across ceramic!
            if fkey != "phi_v":
                val = np.ma.masked_where(~pmask_full, val)
                ax.set_facecolor("#2b2d30")

            im = ax.pcolormesh(Z, R, val, shading="auto", cmap=cmap_name, vmin=vmin, vmax=vmax)

            # Magnetic flux contours (cusp field lines)
            ax.contour(Z, R, np.abs(psi_full), levels=psi_levels, colors="#ffffff", linewidths=0.55, alpha=0.55)

            # Draw ceramic chamber wall silhouette cleanly on top and bottom
            for sgn in (1.0, -1.0):
                wall_z = [0.0, z_cone, z_exit, z_exit, 0.0, 0.0]
                wall_r = [sgn * r_bore, sgn * r_bore, sgn * r_exit, sgn * r_outer, sgn * r_outer, sgn * r_bore]
                if fkey == "phi_v":
                    ax.plot(wall_z[:3], wall_r[:3], color="#111111", lw=1.6)
                    ax.plot([z_exit, z_exit], [sgn * r_exit, sgn * r_outer], color="#111111", lw=1.4)
                else:
                    ax.fill(wall_z, wall_r, facecolor="#3f434a", edgecolor="#d4d7dd", lw=1.1, hatch="///", alpha=0.92, zorder=4)

            # Mark cusp planes
            for zc_mm in geom.get("cusp_planes_mm", []):
                ax.axvline(zc_mm, color="#ffffff", lw=0.6, ls=":", alpha=0.45, zorder=5)

            ax.set_xlim(0.0, float(z_mm[-1]))
            ax.set_ylim(-r_outer, r_outer)
            ax.grid(False)
            if row_idx == 0:
                ax.set_title(ctitle, fontsize=9.6, pad=6)
            if row_idx == 1:
                ax.set_xlabel("Axial position $z$ (mm)", fontsize=8.5)
            if col_idx == 0:
                ax.set_ylabel(f"{row_title}\n$r$ (mm)", fontsize=8.2)
            # Per-column colorbar below bottom row
            if row_idx == 1:
                cbar = fig.colorbar(im, ax=axes[:, col_idx], orientation="horizontal", fraction=0.06, pad=0.14, aspect=26)
                cbar.ax.tick_params(labelsize=7.6)

    _save(fig, "fig7_2d_thruster_fields")


def make_fig8_charoy2019_hall() -> None:
    """Charoy et al. (2019) LANDMARK 2D Hall thruster: 2D ECDI wave maps + 1D steady-state axial overlays."""
    src_npz = REPO_ROOT / "scratch/gcp_h1_charoy2019_results/h1_charoy2019_steady_20us_h100/charoy_20us_explicit_h100.npz"
    if not src_npz.exists():
        print("[fig] skipping fig8_charoy2019_hall (missing H100 20 us Charoy snapshot)")
        return

    z = np.load(src_npz)
    x_cm = np.asarray(z["x_m"], dtype=float) * 100.0
    y_cm = np.asarray(z["y_m"], dtype=float) * 100.0
    X, Y = np.meshgrid(x_cm, y_cm, indexing="ij")  # (nx+1, ny)

    ey_kv = np.asarray(z["e_y_xy"], dtype=float) * 1e-3
    ni_2d = np.asarray(z["ni_xy"], dtype=float) * 1e-17
    ni_x = np.asarray(z["ni_x"], dtype=float) * 1e-17
    ex_x = np.asarray(z["ex_x"], dtype=float) * 1e-3
    te_x = np.asarray(z["te_x"], dtype=float)
    vix_x = np.asarray(z["vix_x"], dtype=float) * 1e-3

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 6.2))

    # Panel (a): 2D azimuthal ECDI wave field E_y(x, y)
    ax = axes[0, 0]
    vmax_ey = float(np.percentile(np.abs(ey_kv), 98.5))
    im_ey = ax.pcolormesh(X, Y, ey_kv, shading="auto", cmap="coolwarm", vmin=-vmax_ey, vmax=vmax_ey)
    ax.axvline(0.75, color="#111111", lw=1.1, ls="--", alpha=0.8)
    ax.text(0.79, 1.13, r"$x_{B_{\max}}$", fontsize=8.0, fontweight="bold", color="#111111")
    ax.set_ylabel("Azimuthal $y$ (cm)")
    ax.set_xlabel("Axial $x$ (cm)")
    ax.set_title(r"(a) Azimuthal ECDI Wave Field $E_y(x,y)$ at $t = 20\,\mu\mathrm{s}$ (H100)")
    ax.grid(False)
    cb1 = fig.colorbar(im_ey, ax=ax, pad=0.02, fraction=0.048)
    cb1.set_label(r"$E_y$ (kV/m)", fontsize=8.2)
    cb1.ax.tick_params(labelsize=7.5)

    # Panel (b): 2D ion density n_i(x, y) showing ionization peak & ECDI striations
    ax = axes[0, 1]
    im_ni = ax.pcolormesh(X, Y, ni_2d, shading="auto", cmap="inferno", vmin=0.0, vmax=float(np.percentile(ni_2d, 99.5)))
    ax.axvline(0.75, color="#ffffff", lw=1.1, ls="--", alpha=0.75)
    ax.text(0.79, 1.13, r"$x_{B_{\max}}$", fontsize=8.0, fontweight="bold", color="#ffffff")
    ax.set_ylabel("Azimuthal $y$ (cm)")
    ax.set_xlabel("Axial $x$ (cm)")
    ax.set_title(r"(b) Ion Density $n_i(x,y)$ at $t = 20\,\mu\mathrm{s}$ ($7.68\times 10^6$ Particles)")
    ax.grid(False)
    cb2 = fig.colorbar(im_ni, ax=ax, pad=0.02, fraction=0.048)
    cb2.set_label(r"$n_i$ ($\times 10^{17}\,\mathrm{m}^{-3}$)", fontsize=8.2)
    cb2.ax.tick_params(labelsize=7.5)

    # Panel (c): Axial steady-state n_i(x) & E_x(x) vs Charoy 2019 7-code bands
    ax = axes[1, 0]
    ax.plot(x_cm, ni_x, color="#0072b2", lw=2.1, label=r"$n_i(x)$ (peak $3.70\times 10^{17}\,\mathrm{m}^{-3}$)")
    ax.axhspan(3.4, 4.0, xmin=0.18, xmax=0.35, color="#0072b2", alpha=0.18, label=r"Charoy 7-code $n_{i,\max}$ band")
    ax.set_xlabel("Axial position $x$ (cm)")
    ax.set_ylabel(r"Ion density $n_i$ ($\times 10^{17}\,\mathrm{m}^{-3}$)", color="#0072b2")
    ax.set_xlim(0.0, 2.5)
    ax.set_ylim(0.0, 4.5)
    ax.set_title("(c) Steady-State (16–20 $\\mu$s) $n_i(x)$ & $E_x(x)$ vs. LANDMARK")

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.grid(False)
    # Mask 1-cell anode/cathode sheath spikes when plotting bulk E_x
    ex_bulk = ex_x.copy()
    ex_bulk[:3] = np.nan
    ex_bulk[-3:] = np.nan
    ax_r.plot(x_cm, ex_bulk, color="#d55e00", lw=1.9, ls="--", label=r"$E_x(x)$ (peak $46.9\,$kV/m)")
    ax_r.axhspan(52.0, 58.0, xmin=0.25, xmax=0.45, color="#d55e00", alpha=0.16, label=r"Charoy 7-code $E_{x,\max}$ band")
    ax_r.set_ylabel(r"Axial electric field $E_x$ (kV/m)", color="#d55e00")
    ax_r.set_ylim(-5.0, 68.0)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.92, fontsize=7.3)

    # Panel (d): Axial steady-state T_e(x) & v_ix(x) vs Charoy 2019 7-code bands
    ax = axes[1, 1]
    ax.plot(x_cm, te_x, color="#009e73", lw=2.1, label=r"$T_e(x)$ (peak $52.6\,$eV)")
    ax.axhspan(52.0, 58.0, xmin=0.22, xmax=0.42, color="#009e73", alpha=0.18, label=r"Charoy 7-code $T_{e,\max}$ band")
    ax.set_xlabel("Axial position $x$ (cm)")
    ax.set_ylabel(r"Electron temperature $T_e$ (eV)", color="#009e73")
    ax.set_xlim(0.0, 2.5)
    ax.set_ylim(0.0, 66.0)
    ax.set_title("(d) Steady-State (16–20 $\\mu$s) $T_e(x)$ & $v_{i,x}(x)$ vs. LANDMARK")

    ax_r2 = ax.twinx()
    ax_r2.spines["top"].set_visible(False)
    ax_r2.grid(False)
    ax_r2.plot(x_cm, vix_x, color="#cc79a7", lw=2.0, ls="-.", label=r"$v_{i,x}(x)$ (exit $15.0\,$km/s)")
    ax_r2.axhspan(15.8, 17.2, xmin=0.80, xmax=1.0, color="#cc79a7", alpha=0.20, label=r"Charoy 7-code $v_{i,\mathrm{exit}}$ band")
    ax_r2.set_ylabel(r"Axial ion velocity $v_{i,x}$ (km/s)", color="#a84a7d")
    ax_r2.set_ylim(-4.0, 20.0)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, framealpha=0.92, fontsize=7.3)

    fig.tight_layout()
    _save(fig, "fig8_charoy2019_hall")


def make_fig9_spt100_annular_hall() -> None:
    """Figure 9: SPT-100 annular Hall thruster 2D-rz full-stack H100 fields & LIF comparison."""
    from matplotlib.patches import Rectangle

    candidates = [
        REPO_ROOT / "scratch" / "gcp_h2_spt100_v2_results" / "h2_spt100_fine_10us_h100" / "spt100_fine_h100.npz",
        REPO_ROOT / "scratch" / "gcp_h2_spt100_v2_results" / "h2_spt100_12us_h100" / "spt100_12us_h100.npz",
    ]
    snap_path = next((p for p in candidates if p.exists()), None)
    if snap_path is None:
        print("[skip] fig9: SPT-100 H100 snapshot not yet available")
        return

    d = np.load(snap_path)
    r_mm = np.asarray(d["r_mm"], dtype=float)
    z_mm = np.asarray(d["z_mm"], dtype=float)
    phi_v = np.asarray(d["phi_v"], dtype=float)
    ne_m3 = np.asarray(d["n_e_m3"], dtype=float)
    viz_kms = np.asarray(d["v_iz_kms"], dtype=float)
    psi = np.asarray(d["psi"], dtype=float)
    plasma_mask = np.asarray(d["plasma_mask"], dtype=int) > 0
    cl_z = np.asarray(d["centerline_z_mm"], dtype=float)
    cl_viz = np.asarray(d["centerline_viz_kms"], dtype=float)
    cl_phi = np.asarray(d["centerline_phi_v"], dtype=float)
    lif_z = np.asarray(d["lif_z_mm"], dtype=float)
    lif_v = np.asarray(d["lif_viz_kms"], dtype=float)

    # Mirror axisymmetric (r >= 0) fields across r = 0 for a full thruster cross-section
    r_full = np.concatenate((-r_mm[:0:-1], r_mm))
    Z, R = np.meshgrid(z_mm, r_full)

    def _mirror(arr: np.ndarray) -> np.ndarray:
        return np.vstack((arr[:0:-1, :], arr))

    phi_full = _mirror(phi_v)
    pm_full = _mirror(plasma_mask.astype(float)) > 0.5
    log_ne = np.where(plasma_mask, np.log10(np.maximum(ne_m3, 1.0e14)), np.nan)
    log_ne_full = _mirror(log_ne)
    viz_masked = np.where(plasma_mask, viz_kms, np.nan)
    viz_full = _mirror(viz_masked)
    psi_full = _mirror(psi)

    def _draw_annular_geometry(ax: plt.Axes) -> None:
        # Center iron magnetic pole (r in [-30, +30] mm, z in [0, 25] mm)
        ax.add_patch(Rectangle((0.0, -30.0), 25.0, 60.0, facecolor="#475569", edgecolor="#0f172a", lw=0.9, zorder=5))
        # Inner BN ceramic liners (r in [30, 35] and [-35, -30] mm)
        for r0 in (30.0, -35.0):
            ax.add_patch(Rectangle((0.0, r0), 25.0, 5.0, facecolor="#e2e8f0", edgecolor="#1e293b", hatch="////", lw=0.8, zorder=6))
        # Outer BN ceramic liners (r in [50, 55] and [-55, -50] mm)
        for r0 in (50.0, -55.0):
            ax.add_patch(Rectangle((0.0, r0), 25.0, 5.0, facecolor="#e2e8f0", edgecolor="#1e293b", hatch="////", lw=0.8, zorder=6))
        # Outer iron backing / pole (r in [55, 60] and [-60, -55] mm)
        for r0 in (55.0, -60.0):
            ax.add_patch(Rectangle((0.0, r0), 25.0, 5.0, facecolor="#475569", edgecolor="#0f172a", lw=0.8, zorder=5))
        ax.axvline(25.0, color="#ffffff", lw=0.9, ls="--", alpha=0.65, zorder=7)
        ax.set_xlim(0.0, float(z_mm[-1]))
        ax.set_ylim(-60.0, 60.0)
        ax.set_xlabel("Axial $z$ (mm)")
        ax.set_ylabel("Radial $r$ (mm)")
        ax.grid(False)

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 6.6))

    # Panel (a): Plasma potential phi(r,z) + magnetic flux contours psi
    ax = axes[0, 0]
    phi_plot = np.where(pm_full, phi_full, np.nan)
    im1 = ax.pcolormesh(Z, R, phi_plot, shading="auto", cmap="turbo", vmin=0.0, vmax=340.0)
    psi_levels = np.linspace(float(np.min(psi_full)) * 0.9, float(np.max(psi_full)) * 0.9, 13)
    ax.contour(Z, R, psi_full, levels=psi_levels, colors="white", linewidths=0.65, alpha=0.65, zorder=4)
    _draw_annular_geometry(ax)
    ax.text(12.5, 0.0, "Center\nPole", ha="center", va="center", color="#f8fafc", fontsize=7.8, fontweight="bold", zorder=8)
    ax.set_title(r"(a) Plasma Potential $\phi(r,z)$ & Magnetic Flux $\psi$ (H100)")
    cb1 = fig.colorbar(im1, ax=ax, pad=0.02, fraction=0.048)
    cb1.set_label(r"$\phi$ (V)", fontsize=8.2)
    cb1.ax.tick_params(labelsize=7.5)

    # Panel (b): Electron density log10(n_e)
    ax = axes[0, 1]
    im2 = ax.pcolormesh(Z, R, log_ne_full, shading="auto", cmap="inferno", vmin=15.5, vmax=18.2)
    _draw_annular_geometry(ax)
    ax.text(12.5, 0.0, "Center\nPole", ha="center", va="center", color="#f8fafc", fontsize=7.8, fontweight="bold", zorder=8)
    ax.set_title(r"(b) Electron Density $\log_{10}(n_e/\mathrm{m}^{-3})$")
    cb2 = fig.colorbar(im2, ax=ax, pad=0.02, fraction=0.048)
    cb2.set_label(r"$\log_{10} n_e$", fontsize=8.2)
    cb2.ax.tick_params(labelsize=7.5)

    # Panel (c): Axial Xe+ exhaust velocity v_iz(r,z)
    ax = axes[1, 0]
    im3 = ax.pcolormesh(Z, R, viz_full, shading="auto", cmap="viridis", vmin=0.0, vmax=17.5)
    _draw_annular_geometry(ax)
    ax.set_title(r"(c) Axial $\mathrm{Xe}^+$ Velocity $v_{iz}(r,z)$ (Annular Exhaust)")
    cb3 = fig.colorbar(im3, ax=ax, pad=0.02, fraction=0.048)
    cb3.set_label(r"$v_{iz}$ (km/s)", fontsize=8.2)
    cb3.ax.tick_params(labelsize=7.5)

    # Panel (d): Centerline v_iz(z) vs experimental LIF + centerline phi(z)
    ax = axes[1, 1]
    ax.axvspan(0.0, 25.0, color="#64748b", alpha=0.09, label="BN channel ($0$–$25$ mm)")
    ax.axvline(25.0, color="#475569", lw=1.1, ls=":", alpha=0.85)
    ax.plot(cl_z, cl_viz, color="#0072b2", lw=2.2, label=r"GraPHIC $v_{iz}(z)$ ($r=42.5$ mm)")
    ax.scatter(
        lif_z, lif_v, color="#d55e00", edgecolor="#ffffff", s=44, zorder=6, linewidth=0.7,
        label="Exp. LIF (Hargus & Cappelli 2001)",
    )
    ax.set_xlabel("Axial position $z$ (mm)")
    ax.set_ylabel(r"Axial $\mathrm{Xe}^+$ velocity $v_{iz}$ (km/s)", color="#0072b2")
    ax.set_xlim(0.0, float(cl_z[-1]))
    ax.set_ylim(-2.0, 20.5)
    ax.set_title(r"(d) Channel-Centerline $v_{iz}(z)$ & $\phi(z)$ vs. SPT-100 LIF")

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.grid(False)
    ax_r.plot(cl_z, cl_phi, color="#009e73", lw=1.8, ls="--", label=r"GraPHIC $\phi(z)$ (V)")
    ax_r.set_ylabel(r"Plasma potential $\phi$ (V)", color="#009e73")
    ax_r.set_ylim(-20.0, 360.0)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center left", bbox_to_anchor=(0.01, 0.50), frameon=True, framealpha=0.94, fontsize=7.2)

    fig.tight_layout()
    _save(fig, "fig9_spt100_annular_hall")


def main() -> None:
    make_fig1_energy_conservation()
    make_fig2_turner2013()
    make_fig3_ablation_3gpu()
    make_fig4_sheath_and_brandt()
    make_fig5_3d3v_spokes()
    make_fig6_3d_cartesian_spoke()
    make_fig7_2d_thruster_fields()
    make_fig8_charoy2019_hall()
    make_fig9_spt100_annular_hall()
    print("[done] all publication figures generated.")


if __name__ == "__main__":
    main()
