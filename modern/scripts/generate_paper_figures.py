#!/usr/bin/env python3
"""Generate publication-grade PDF and 300-DPI PNG figures for the Open-CFT PIC paper.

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
        "exact_ecsim_mg": ("Exact ECsim-MG (Open-CFT)", "#009e73", "-", "D"),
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

        ax.plot(x_cm, ni, color="#0072b2", lw=2.0, label=r"Open-CFT $n_i(x)$")
        ax.plot(x_cm, ne, color="#d55e00", lw=1.6, ls="--", label=r"Open-CFT $n_e(x)$")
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
    ax3d = fig.add_axes([0.00, 0.20, 0.37, 0.72], projection="3d")
    ax3d.set_facecolor("none")

    # 1) Outer shell (r = 3.7 mm) with front-facing 95-deg cutaway aimed directly at camera (azim=-52)
    # Camera looks from (-x, +y) toward origin along +z; cutaway opens theta in [-0.82*pi, -0.30*pi]
    th_open_lo, th_open_hi = -0.82 * np.pi, -0.28 * np.pi
    th_shell = np.linspace(th_open_hi, th_open_lo + 2.0 * np.pi, 108)
    z_shell = np.linspace(0.25, zmax - 0.25, 72)
    TH_s, Z_s = np.meshgrid(th_shell, z_shell)
    R_s = np.full_like(TH_s, 3.72)
    V_s = eval_dphi(R_s, TH_s, Z_s)
    ax3d.plot_surface(
        Z_s, R_s * np.cos(TH_s), R_s * np.sin(TH_s),
        facecolors=cmap(norm(V_s)),
        rstride=1, cstride=1, linewidth=0, antialiased=True, shade=False, alpha=0.96,
    )

    # 2) Two internal cutaway meridional wedges exposed to the viewer
    r_cut = np.linspace(0.0, 3.72, 36)
    z_cut = np.linspace(0.25, zmax - 0.25, 64)
    R_c, Z_c = np.meshgrid(r_cut, z_cut)
    for th0 in (th_open_lo, th_open_hi):
        TH_c = np.full_like(R_c, th0)
        V_c = eval_dphi(R_c, TH_c, Z_c)
        ax3d.plot_surface(
            Z_c, R_c * np.cos(TH_c), R_c * np.sin(TH_c),
            facecolors=cmap(norm(V_c)),
            rstride=1, cstride=1, linewidth=0, antialiased=True, shade=False, alpha=0.99,
        )

    # 3) Exit-end circular disk slice at z = 7.75 mm
    r_cap = np.linspace(0.0, 3.72, 36)
    th_cap = np.linspace(0.0, 2.0 * np.pi, 96)
    R_e, TH_e = np.meshgrid(r_cap, th_cap)
    Z_e = np.full_like(R_e, zmax - 0.25)
    V_e = eval_dphi(R_e, TH_e, Z_e)
    ax3d.plot_surface(
        Z_e, R_e * np.cos(TH_e), R_e * np.sin(TH_e),
        facecolors=cmap(norm(V_e)),
        rstride=1, cstride=1, linewidth=0, antialiased=True, shade=False, alpha=0.96,
    )

    # 4) Outer bore wireframe rings (anode, cusp midplane z=4mm highlighted, exit)
    th_ring = np.linspace(0.0, 2.0 * np.pi, 120)
    for zr, col, lw, ls in [
        (0.25, "#333333", 1.1, "-"),
        (4.0, "#111111", 1.9, "--"),
        (zmax - 0.25, "#333333", 1.1, "-"),
    ]:
        ax3d.plot(
            np.full_like(th_ring, zr),
            rmax * np.cos(th_ring),
            rmax * np.sin(th_ring),
            color=col, lw=lw, ls=ls, zorder=10,
        )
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
    fig.text(0.185, 0.915, r"(a) 3D Cartesian Cutaway $\delta\phi(x,y,z)$ ($t=200\,$ns)",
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


def main() -> None:
    make_fig1_energy_conservation()
    make_fig2_turner2013()
    make_fig3_ablation_3gpu()
    make_fig4_sheath_and_brandt()
    make_fig5_3d3v_spokes()
    make_fig6_3d_cartesian_spoke()
    print("[done] all 6 publication figures generated.")


if __name__ == "__main__":
    main()
