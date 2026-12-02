"""Generate publication-grade white-background engine cross-sections & quantitative charts
for all 5 Universal Electric-Propulsion H100 benchmarks:

  - Fig. 10 (fig10_nstar_git_cross_sections.{png,pdf}):
      (a) NSTAR Single-Aperture 2D-rz Ion Optics cross-section (fast Xe+ beamlet, hatched +1100 V/-180 V Mo grids, meniscus & CEX contours)
      (b) NSTAR Ion Optics centerline potential phi(z), exhaust speed v_iz(z), and CEX Mo barrel erosion rate
      (c) Unscaled 30 cm NSTAR 3-Ring-Cusp Discharge Chamber cross-section (log10 n_e, exact psi magnetic-cusp contours, Sm2Co17 rings)
      (d) NSTAR Chamber radial extracted beam profile J_i(r) & Xe2+/Xe+ ratio vs. NSTAR TH15 reference bands

  - Fig. 11 (fig11_penning_nozzle_electrospray.{png,pdf}):
      (a) LANDMARK 2D Penning Crossed-Field Spoke 2D cavity cross-section n_i(x,y) + potential contours
      (b) LANDMARK Penning spontaneous m=1 spoke growth & radial plasma profile (42.5 kHz, 0.140 ns/p-step)
      (c) Magnetic Nozzle mirrored 2D-rz cross-section v_iz(r,z) + Biot-Savart psi contours + ion streamlines (inward detachment!)
      (d) Magnetic Nozzle centerline Mach M(z), potential phi(z), and anisotropic mirror cooling T_e_perp / T_e_par(z)
      (e) Electrospray ILIS mirrored 2D-rz cross-section: Upper (+r) Full Hybrid P3M (theta_95=20.2 deg) vs Lower (-r) PM-Only Ablation (theta_95=3.1 deg)
      (f) Real H100 Synthetic 0.50 m Time-of-Flight (ToF) Mass Spectrum (EMI+ monomer, accel.-zone fragmentation ramp, dimer, trimer)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
import numpy as np
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parents[2]
H100_DIR = REPO_ROOT / "scratch" / "gcp_ep_5thrusters_results"
FIG_DIR = REPO_ROOT / "modern" / "paper" / "figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.3,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
})


def _mirror_rz(r: np.ndarray, field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mirror a (nr, nz) cylindrical field across r = 0 to produce (-r_max..+r_max, nz)."""
    r_full = np.concatenate([-r[:0:-1], r])
    f_full = np.concatenate([field[:0:-1, :], field], axis=0)
    return r_full, f_full


def build_fig10_nstar_git() -> None:
    g1 = np.load(H100_DIR / "g1_nstar_git_optics_h100" / "g1_git_optics_h100.npz")
    g2 = np.load(H100_DIR / "g2_nstar_git_discharge_h100" / "g2_git_discharge_h100.npz")

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), dpi=240)
    fig.subplots_adjust(left=0.068, right=0.955, top=0.945, bottom=0.075, wspace=0.25, hspace=0.31)

    # ---- (a) NSTAR Ion Optics Full Mirrored Cross-Section ----
    ax = axes[0, 0]
    r1 = g1["r_mm"]
    z1 = g1["z_mm"]
    ni_fast_raw = g1["n_i_fast_m3"].copy()
    # Smooth single-cell r=0 axis display singularity (zero cylindrical volume at r=0)
    ni_fast_raw[0, :] = ni_fast_raw[1, :]
    ni_fast = np.log10(np.maximum(ni_fast_raw, 1.0e13))
    ni_cex_smooth = gaussian_filter(g1["n_i_cex_m3"], sigma=(1.4, 2.2))
    ni_cex = np.log10(np.maximum(ni_cex_smooth, 1.0e10))
    phi1 = g1["phi_v"]
    emask = g1["electrode_mask"]

    r1_m, nif_m = _mirror_rz(r1, ni_fast)
    _, cex_m = _mirror_rz(r1, ni_cex)
    _, phi1_m = _mirror_rz(r1, phi1)
    _, em_m = _mirror_rz(r1, emask.astype(np.float64))

    im = ax.pcolormesh(z1, r1_m, nif_m, cmap="inferno", vmin=14.2, vmax=17.3, shading="auto")
    # Overlay equipotential contours showing curved meniscus (+1100 V) and -58 V accel saddle
    cs = ax.contour(z1, r1_m, phi1_m, levels=[-100, -50, 0, 250, 600, 1050], colors="#e0f2fe", linewidths=0.80, alpha=0.88)
    ax.clabel(cs, fmt="%d V", fontsize=6.2, inline=True, inline_spacing=2)
    # Highlight smoothed CEX slow-ion cloud contours in bright cyan
    ax.contour(z1, r1_m, cex_m, levels=[12.8, 13.4, 14.0], colors="#22d3ee", linewidths=0.95, linestyles="--")

    # Mask & hatch solid Mo electrodes (exact from electrode_mask)
    solid = np.ma.masked_where(em_m < 0.5, np.ones_like(em_m))
    ax.pcolormesh(z1, r1_m, solid, cmap=matplotlib.colors.ListedColormap(["#475569"]), shading="auto", zorder=4)
    for sign in (+1, -1):
        for (z0, dz, r0, r1_e, lbl_c) in [
            (1.50, 0.38, 0.955, r1[-1], "#94a3b8"),
            (2.54, 0.51, 0.570, r1[-1], "#64748b"),
        ]:
            y0 = r0 if sign > 0 else -r1_e
            h = r1_e - r0
            ax.add_patch(Rectangle((z0, y0), dz, h, facecolor=lbl_c, edgecolor="#0f172a", hatch="////", lw=0.8, zorder=5))

    ax.text(1.52, 0.0, "Meniscus", color="#fef08a", fontsize=7.0, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#0f172a", edgecolor="none", alpha=0.70), zorder=6)
    ax.text(1.18, 0.99, "Screen\n+1.1 kV", color="white", fontsize=6.3, fontweight="bold", ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#0f172a", edgecolor="none", alpha=0.65), zorder=6)
    ax.text(3.16, 0.85, "Accel\n-180 V", color="white", fontsize=6.3, fontweight="bold", ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#0f172a", edgecolor="none", alpha=0.65), zorder=6)
    ax.text(5.4, -0.78, "CEX slow-ion\ncloud (dashed)", color="#67e8f9", fontsize=6.8, fontweight="bold", ha="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#0f172a", edgecolor="#22d3ee", alpha=0.78, lw=0.6), zorder=6)

    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label(r"Fast Xe$^+$ $\log_{10}(n_i/\mathrm{m}^{-3})$", fontsize=7.8)
    ax.set_xlim(0.0, float(z1[-1]))
    ax.set_ylim(-float(r1[-1]), float(r1[-1]))
    ax.set_xlabel("Axial position $z$ (mm)")
    ax.set_ylabel("Radial position $r$ (mm)")
    ax.set_title("(a) NSTAR Ion Optics Cross-Section & CEX Cloud (H100)")

    # ---- (b) NSTAR Ion Optics Centerline Potential & Beam-Core Exhaust Speed ----
    ax = axes[0, 1]
    ax2 = ax.twinx()
    # Beam-core density-weighted radial mean axial speed (eliminates r=0 zero-volume sampling dropouts!)
    core = r1 <= 0.40
    w_r = np.maximum(g1["n_i_fast_m3"][core, :], 0.0) * np.maximum(r1[core, None], 0.01)
    w_sum = np.sum(w_r, axis=0)
    viz_beam = np.divide(np.sum(w_r * g1["v_iz_kms"][core, :], axis=0), np.maximum(w_sum, 1e-30))

    l1, = ax.plot(z1, viz_beam, color="#1d4ed8", lw=2.1, label=r"Beam-core $\langle v_{iz}\rangle(z)$ (40.61 km/s)")
    ax.axhline(40.71, color="#1d4ed8", ls=":", lw=1.1, alpha=0.75, label=r"Ideal $\sqrt{2eV_p/m_{\mathrm{Xe}}}$ (40.71 km/s)")
    l2, = ax2.plot(z1, g1["axis_phi_v"], color="#dc2626", lw=1.9, ls="--", label=r"Centerline $\phi(z)$ (saddle $-58.0$ V)")
    ax2.axhline(0.0, color="#64748b", ls="-", lw=0.7, alpha=0.6)
    ax.axvspan(1.50, 1.88, color="#cbd5e1", alpha=0.38)
    ax.axvspan(2.54, 3.05, color="#94a3b8", alpha=0.38)
    j_min = int(np.argmin(g1["axis_phi_v"]))
    ax2.scatter([z1[j_min]], [g1["axis_phi_v"][j_min]], color="#dc2626", s=30, zorder=6)
    ax2.annotate(
        f"Saddle: {g1['axis_phi_v'][j_min]:.1f} V\n(backstreaming blocked)",
        xy=(z1[j_min], g1["axis_phi_v"][j_min]), xytext=(4.25, -145.0),
        fontsize=7.0, color="#991b1b", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=0.9),
    )
    ax.text(
        0.97, 0.38,
        "H100 (38.3 s · 15.9× vs. 24c CPU)\n"
        "Direct imp.: 0.0000%\n"
        "Mo barrel erosion: 0.0138 mm/khr\n"
        "(NASA 8.2 khr LDT: ~0.019)",
        transform=ax.transAxes, ha="right", va="center", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8fafc", edgecolor="#94a3b8", lw=0.7),
    )
    ax.set_xlim(0.0, float(z1[-1]))
    ax.set_ylim(-1.0, 46.0)
    ax2.set_ylim(-220.0, 1250.0)
    ax.set_xlabel("Axial position $z$ (mm)")
    ax.set_ylabel(r"Axial Xe$^+$ velocity $v_{iz}$ (km/s)", color="#1d4ed8")
    ax2.set_ylabel(r"Centerline potential $\phi$ (V)", color="#dc2626")
    ax.tick_params(axis="y", labelcolor="#1d4ed8")
    ax2.tick_params(axis="y", labelcolor="#dc2626")
    ax.grid(True, alpha=0.3)
    ax.set_title("(b) Optics Acceleration, Saddle Barrier & CEX Erosion")
    lines_b = [l1, l2]
    ax.legend(lines_b, [ln.get_label() for ln in lines_b], loc="center right", bbox_to_anchor=(0.98, 0.68), framealpha=0.92)

    # ---- (c) Unscaled 30 cm NSTAR Ring-Cusp Discharge Chamber Cross-Section ----
    ax = axes[1, 0]
    r2_cm = g2["r_mm"] * 0.1
    z2_cm = g2["z_mm"] * 0.1
    ne2 = np.log10(np.maximum(g2["n_e_m3"], 1.0e13))
    psi2 = g2["psi"]
    r2_m, ne2_m = _mirror_rz(r2_cm, ne2)
    _, psi2_m = _mirror_rz(r2_cm, np.abs(psi2))

    ne2_hi = float(np.percentile(ne2, 99.5))
    im2 = ax.pcolormesh(z2_cm, r2_m, ne2_m, cmap="plasma", vmin=ne2_hi - 2.3, vmax=ne2_hi, shading="auto")
    psi_lvls = np.linspace(0.03, 0.85, 11) * float(np.max(np.abs(psi2)))
    ax.contour(z2_cm, r2_m, psi2_m, levels=psi_lvls, colors="white", linewidths=0.75, alpha=0.82)

    # Mark the 3 alternating Sm2Co17 permanent magnet rings along outer wall (r = +/- 15 cm)
    for zm, pol in [(0.6, "N"), (8.0, "S"), (14.7, "N")]:
        for sign in (+1, -1):
            y0 = 15.0 if sign > 0 else -16.4
            ax.add_patch(Rectangle((zm - 0.55, y0), 1.1, 1.4, facecolor="#f59e0b", edgecolor="#0f172a", lw=0.8, zorder=6))
            ax.text(zm, y0 + 0.7, pol, color="#0f172a", fontsize=6.3, fontweight="bold", ha="center", va="center", zorder=7)
    # Hollow cathode orifice at z=0, r=0
    ax.add_patch(Rectangle((-0.6, -1.3), 1.2, 2.6, facecolor="#cbd5e1", edgecolor="#0f172a", hatch="////", lw=0.8, zorder=6))
    ax.text(1.0, 0.0, "Cathode", color="white", fontsize=6.8, fontweight="bold", ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#0f172a", edgecolor="none", alpha=0.65), zorder=7)
    ax.axvline(16.0, color="#0f172a", lw=1.8, ls="--")
    ax.text(15.6, -12.6, "Screen Grid", color="white", fontsize=6.8, fontweight="bold", ha="right",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#0f172a", edgecolor="none", alpha=0.65), zorder=7)
    ax.text(8.0, 0.0, "Field-free magnetic bucket\n(|B| = 0.97 mT; cusps 175–180 mT)",
            color="#fef9c3", fontsize=6.8, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#0f172a", edgecolor="#f59e0b", alpha=0.72, lw=0.6), zorder=7)

    cb2 = fig.colorbar(im2, ax=ax, pad=0.02, fraction=0.046)
    cb2.set_label(r"$\log_{10}(n_e/\mathrm{m}^{-3})$", fontsize=7.8)
    ax.set_xlim(-0.6, 16.3)
    ax.set_ylim(-16.5, 16.5)
    ax.set_xlabel("Axial position $z$ (cm)")
    ax.set_ylabel("Radial position $r$ (cm)")
    ax.set_title(r"(c) Unscaled 30 cm NSTAR Ring-Cusp Chamber ($\nabla\cdot\mathbf{B}=6.9\times 10^{-17}$)")

    # ---- (d) NSTAR Chamber Radial Beam Profile & Doubly-Charged Ratio ----
    ax = axes[1, 1]
    j_beam = g2["j_beam_r"]
    j_norm = j_beam / max(float(np.max(j_beam)), 1e-12)
    b_mag_axis_mt = np.hypot(g2["b_r_t"][0, :], g2["b_z_t"][0, :]) * 1e3
    b_mag_wall_mt = np.hypot(g2["b_r_t"][-1, :], g2["b_z_t"][-1, :]) * 1e3

    ax.plot(r2_cm, j_norm, color="#0284c7", lw=2.1, label=r"Normalized screen $J_i(r)/J_{i,\max}$ ($F_r=0.588$)")
    ax.fill_between(r2_cm, 0.0, j_norm, color="#0284c7", alpha=0.14)
    ax.axhline(0.588, color="#0284c7", ls="--", lw=1.1, label=r"Mean flatness $F_r = 0.588$ (NSTAR ref 0.45–0.65)")
    ax.axhspan(0.45, 0.65, color="#bbf7d0", alpha=0.35, label="NSTAR TH15 flatness band (0.45–0.65)")

    # Inset showing outer-wall 3-ring cusp |B|(z) vs axis field-free bucket |B|(z)
    ins = ax.inset_axes([0.45, 0.48, 0.51, 0.44])
    ins.plot(z2_cm, b_mag_wall_mt, color="#d97706", lw=1.5, label="Wall cusps")
    ins.plot(z2_cm, b_mag_axis_mt, color="#2563eb", lw=1.4, ls="--", label="Axis bucket")
    ins.set_xlabel("$z$ (cm)", fontsize=6.6, labelpad=1)
    ins.set_ylabel("$|B|$ (mT)", fontsize=6.6, labelpad=1)
    ins.tick_params(labelsize=6.2)
    ins.grid(True, alpha=0.3)
    ins.legend(fontsize=6.0, loc="upper center", framealpha=0.9)
    ins.set_title("3-Ring Cusp $|B|$ Profile", fontsize=6.8, pad=2)

    ax.text(
        0.03, 0.25,
        "H100 (97.1 s · 7.8–25.5× vs. 24c CPU)\n"
        r"$I(\mathrm{Xe}^{2+})/I(\mathrm{Xe}^+) = 0.156$ (ref 0.10–0.18)" + "\n"
        r"$I_d = 12.39$ A (ref 13.1 A) · 16.0× conf.",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#f8fafc", edgecolor="#94a3b8", lw=0.7),
    )
    ax.set_xlim(0.0, 15.0)
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("Screen-grid radius $r$ (cm)")
    ax.set_ylabel(r"Normalized extracted $J_i(r)/J_{i,\max}$")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.01), fontsize=6.5, framealpha=0.94)
    ax.set_title("(d) Radial Beam Flatness & 3-Ring Magnetic Bucket")

    out_png = FIG_DIR / "fig10_nstar_git_cross_sections.png"
    out_pdf = FIG_DIR / "fig10_nstar_git_cross_sections.pdf"
    fig.savefig(out_png, dpi=240)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"[fig10] wrote {out_png} and {out_pdf}")


def build_fig11_penning_nozzle_electrospray() -> None:
    p6 = np.load(H100_DIR / "p6_landmark_penning_spoke_h100" / "p6_penning_spoke_h100.npz")
    m1 = np.load(H100_DIR / "m1_magnetic_nozzle_h100" / "m1_magnetic_nozzle_h100.npz")
    e4 = np.load(H100_DIR / "e4_electrospray_p3m_h100" / "e4_electrospray_p3m_h100.npz")
    e4_pm = np.load(H100_DIR / "e4_electrospray_pm_only_h100" / "e4_electrospray_pm_only_h100.npz")

    fig, axes = plt.subplots(3, 2, figsize=(12.2, 11.0), dpi=240)
    fig.subplots_adjust(left=0.068, right=0.955, top=0.960, bottom=0.052, wspace=0.25, hspace=0.34)

    # =========================================================================
    # ROW 1: LANDMARK 2D PENNING CROSSED-FIELD SPOKE
    # =========================================================================
    ax = axes[0, 0]
    x_cm = p6["x_cm"]
    y_cm = p6["y_cm"]
    ni_p6 = p6["n_i_m3"] * 1e-16
    phi_p6 = p6["phi_v"]

    im = ax.pcolormesh(x_cm, y_cm, ni_p6.T, cmap="inferno", vmin=0.0, vmax=float(np.percentile(ni_p6, 99.6)), shading="auto")
    ax.contour(x_cm, y_cm, phi_p6.T, levels=7, colors="#e0f2fe", linewidths=0.7, alpha=0.78)
    ax.set_aspect("equal")
    # Grounded metallic border highlight
    for sp in ax.spines.values():
        sp.set_edgecolor("#0f172a")
        sp.set_linewidth(1.8)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label(r"$n_i$ ($10^{16}\,\mathrm{m}^{-3}$)", fontsize=7.8)
    ax.text(
        0.03, 0.96,
        "Grounded 5×5 cm cavity ($\\phi=0$ V)\n$B_z = 10$ mT · 7.39M live p",
        transform=ax.transAxes, va="top", ha="left", color="white", fontsize=6.9, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#0f172a", edgecolor="#94a3b8", alpha=0.75, lw=0.6),
    )
    ax.set_xlabel("$x$ (cm)")
    ax.set_ylabel("$y$ (cm)")
    ax.set_title("(a) LANDMARK 2D Penning Cross-Section $n_i(x,y)$ & $\\phi$ Contours")

    ax = axes[0, 1]
    t_us = p6["t_us"]
    m1_amp = p6["m1_amp"]
    m2_amp = p6["m2_amp"]
    m3_amp = p6["m3_amp"]
    ax.plot(t_us, m1_amp, color="#dc2626", lw=1.9, label=r"$m=1$ dipole spoke (42.5 kHz, 3.47 km/s)")
    ax.plot(t_us, m2_amp, color="#2563eb", lw=1.3, alpha=0.85, label=r"$m=2$ mode")
    ax.plot(t_us, m3_amp, color="#059669", lw=1.2, ls="--", alpha=0.85, label=r"$m=3$ mode")

    # Inset: time-averaged radial density & potential profile
    ins = ax.inset_axes([0.51, 0.44, 0.44, 0.46])
    r_p6 = p6["r_cm"]
    ins.plot(r_p6, p6["ni_r_m3"] * 1e-16, color="#7c3aed", lw=1.6, label=r"$n_i(r)$")
    ins2 = ins.twinx()
    ins2.plot(r_p6, p6["phi_r_v"], color="#d97706", lw=1.4, ls="--", label=r"$\phi(r)$")
    ins.set_ylim(0.0, max(float(np.max(p6["ni_r_m3"] * 1e-16)) * 1.15, 2.8))
    ins.set_xlabel("$r$ (cm)", fontsize=6.4, labelpad=1)
    ins.set_ylabel(r"$n_i$ ($10^{16}$)", fontsize=6.4, color="#7c3aed", labelpad=1)
    ins2.set_ylabel(r"$\phi$ (V)", fontsize=6.4, color="#d97706", labelpad=1)
    ins.tick_params(labelsize=6.0)
    ins2.tick_params(labelsize=6.0, labelcolor="#d97706")
    ins.grid(True, alpha=0.3)
    ins.set_title("Time-Avg. Radial Profile", fontsize=6.6, pad=2)

    ax.text(
        0.03, 0.96,
        "H100 8.59 min (0.140 ns/p-st)\n418× p-st vs. 24c CPU (59.8 h)\n$T_e = 5.92$ eV · $|\\phi_0| = 50.6$ V",
        transform=ax.transAxes, va="top", ha="left", fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#f8fafc", edgecolor="#94a3b8", lw=0.7),
    )
    ax.set_ylim(-0.001, 0.056)
    ax.set_xlabel(r"Time $t$ ($\mu$s)")
    ax.set_ylabel(r"Azimuthal mode amplitude $\delta n_m / \langle n \rangle$")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=6.7, framealpha=0.92)
    ax.set_title("(b) Penning Spoke Mode Evolution & Radial Plasma Profile")

    # =========================================================================
    # ROW 2: AXISYMMETRIC MAGNETIC NOZZLE / HELICON PLUME & DETACHMENT
    # =========================================================================
    ax = axes[1, 0]
    rm_cm = m1["r_mm"] * 0.1
    zm_cm = m1["z_mm"] * 0.1
    viz_m = np.maximum(m1["v_iz_kms"], 0.0).copy()
    viz_m[0, :] = viz_m[1, :]  # smooth r=0 zero-volume axis display row
    psi_m = np.abs(m1["psi"])
    rm_full, viz_full = _mirror_rz(rm_cm, viz_m)
    _, psi_full = _mirror_rz(rm_cm, psi_m)

    im_m = ax.pcolormesh(zm_cm, rm_full, viz_full, cmap="viridis", vmin=0.0, vmax=float(np.percentile(viz_m, 99.5)), shading="auto")
    # Exact Biot-Savart magnetic flux contours (white dashed = flaring B-field!)
    psi_lvls_m = np.geomspace(float(np.max(psi_m)) * 0.03, float(np.max(psi_m)) * 0.78, 8)
    ax.contour(zm_cm, rm_full, psi_full, levels=psi_lvls_m, colors="white", linewidths=0.85, linestyles="--", alpha=0.85)
    # Overlay actual ion velocity streamlines in bright amber/orange proving theta_ion < theta_B detachment!
    vr_full = np.concatenate([-m1["v_ir_kms"][:0:-1, :], m1["v_ir_kms"]], axis=0)
    seed_r = np.array([-1.2, -0.8, -0.4, 0.4, 0.8, 1.2])
    seed_pts = np.column_stack([np.full_like(seed_r, 0.5), seed_r])
    ax.streamplot(
        zm_cm, rm_full, viz_full, vr_full, start_points=seed_pts,
        color="#fbbf24", linewidth=1.25, arrowsize=0.85, integration_direction="forward", density=2.0,
    )
    # Throat solenoid coil cross-section at z in [-0.7, 0.7], r in [2.3, 3.8] cm
    for sign in (+1, -1):
        y0 = 2.3 if sign > 0 else -3.8
        ax.add_patch(Rectangle((-0.6, y0), 1.3, 1.5, facecolor="#b45309", edgecolor="#0f172a", hatch="xxxx", lw=0.8, zorder=6))
    ax.text(0.8, 3.05, "Solenoid\n30 mT", color="white", fontsize=6.4, fontweight="bold", ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#78350f", edgecolor="none", alpha=0.85), zorder=7)
    ax.text(
        0.97, 0.06,
        "White dashed: B-flux ($\\theta_B = 52.0^\\circ$)\nAmber arrows: Ar$^+$ streamlines ($\\theta_i = 46.4^\\circ$)\nInward detachment: $\\Delta\\theta = +5.56^\\circ$",
        transform=ax.transAxes, ha="right", va="bottom", color="white", fontsize=6.6, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#0f172a", edgecolor="#fbbf24", alpha=0.82, lw=0.7), zorder=7,
    )
    cb_m = fig.colorbar(im_m, ax=ax, pad=0.02, fraction=0.046)
    cb_m.set_label(r"Ar$^+$ $v_{iz}$ (km/s)", fontsize=7.8)
    ax.set_xlim(-0.6, float(zm_cm[-1]))
    ax.set_ylim(-float(rm_cm[-1]), float(rm_cm[-1]))
    ax.set_xlabel("Axial position $z$ (cm)")
    ax.set_ylabel("Radial position $r$ (cm)")
    ax.set_title(r"(c) Magnetic Nozzle Cross-Section: $v_{iz}(r,z)$, $\psi$ & Detachment")

    ax = axes[1, 1]
    z_cl = m1["cl_z_mm"] * 0.1
    ax2 = ax.twinx()
    l1, = ax.plot(z_cl, m1["cl_mach"], color="#1d4ed8", lw=2.0, label=r"Ion Mach $M(z)$ ($1.22 \to 3.23$ pk)")
    l2, = ax2.plot(z_cl, m1["cl_t_e_perp_ev"], color="#dc2626", lw=1.7, ls="-", label=r"$T_{e\perp}(z)$ ($11.8 \to 0.36$ eV)")
    l3, = ax2.plot(z_cl, m1["cl_t_e_par_ev"], color="#f59e0b", lw=1.6, ls="--", label=r"$T_{e\parallel}(z)$ (parallel cooling)")
    ax.axhline(1.0, color="#64748b", ls=":", lw=0.9)
    ax.text(
        0.97, 0.36,
        "H100 7.85 min (13.1× vs. 24c CPU)\n"
        r"$\nabla\cdot\mathbf{B} = 9.21\times 10^{-17}$ · $Q$ err $= 0.0$" + "\n"
        r"$F_{\mathrm{tot}} = 1.107\,F_0$ ($+10.7\%$ mag. thrust)" + "\n"
        r"Current-free: $I_e/I_i = 1.019$",
        transform=ax.transAxes, ha="right", va="center", fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#f8fafc", edgecolor="#94a3b8", lw=0.7),
    )
    ax.set_xlim(0.0, float(z_cl[-1]))
    ax.set_ylim(0.0, 3.6)
    ax2.set_ylim(0.0, 14.5)
    ax.set_xlabel("Axial position $z$ (cm)")
    ax.set_ylabel("Centerline ion Mach number $M$", color="#1d4ed8")
    ax2.set_ylabel(r"Electron temperature $T_{e\perp}, T_{e\parallel}$ (eV)", color="#dc2626")
    ax.tick_params(axis="y", labelcolor="#1d4ed8")
    ax2.tick_params(axis="y", labelcolor="#dc2626")
    ax.grid(True, alpha=0.3)
    lns = [l1, l2, l3]
    ax.legend(lns, [ln.get_label() for ln in lns], loc="upper right", fontsize=6.6, framealpha=0.92)
    ax.set_title("(d) Supersonic Ambipolar Expansion & Magnetic-Mirror Cooling")

    # =========================================================================
    # ROW 3: ELECTROSPRAY / ILIS HYBRID GPU P3M + PM-ONLY ABLATION + ToF
    # =========================================================================
    ax = axes[2, 0]
    re_um = e4["r_um"]
    ze_um = e4["z_um_grid"]
    phi_e = e4["phi_v"]
    re_full, phi_e_full = _mirror_rz(re_um, phi_e)

    # Subtle background electrostatic potential map + equipotential contours
    ax.pcolormesh(ze_um, re_full, phi_e_full, cmap="Blues", vmin=-20.0, vmax=1550.0, alpha=0.35, shading="auto")
    ax.contour(ze_um, re_full, phi_e_full, levels=[50, 200, 500, 900, 1300], colors="#64748b", linewidths=0.65, alpha=0.75)

    # Split cross-section: UPPER HALF (+r) = REAL H100 FULL P3M IONS; LOWER HALF (-r) = REAL H100 PM-ONLY ABLATION IONS!
    r_p3m = np.hypot(e4["x_um"], e4["y_um"])
    z_p3m = e4["z_um"]
    sp_p3m = e4["species_id"]
    m_p3m = (z_p3m > 78.0) & (z_p3m < 600.0) & (r_p3m < 248.0)
    idx_p3m = np.flatnonzero(m_p3m)[:: max(1, int(np.sum(m_p3m)) // 4500)]
    sp_colors = np.array(["#0284c7", "#d97706", "#9333ea", "#64748b"])
    ax.scatter(z_p3m[idx_p3m], +r_p3m[idx_p3m], c=sp_colors[np.clip(sp_p3m[idx_p3m], 0, 3)], s=1.6, alpha=0.65, edgecolors="none", zorder=4)

    r_pm = np.hypot(e4_pm["x_um"], e4_pm["y_um"])
    z_pm = e4_pm["z_um"]
    m_pm = (z_pm > 78.0) & (z_pm < 600.0) & (r_pm < 248.0)
    idx_pm = np.flatnonzero(m_pm)[:: max(1, int(np.sum(m_pm)) // 4500)]
    ax.scatter(z_pm[idx_pm], -r_pm[idx_pm], c="#dc2626", s=1.6, alpha=0.55, edgecolors="none", zorder=4)

    # Axis symmetry divider
    ax.axhline(0.0, color="#0f172a", ls="--", lw=0.9, zorder=5)
    # Hatched emitter needle (conical tip z=0..80 um, r=55->5 um) + extractor plate (z=230..260 um, r=125..250 um)
    cone_pts = [(0.0, -55.0), (80.0, -5.0), (80.0, 5.0), (0.0, 55.0)]
    ax.add_patch(Polygon(cone_pts, closed=True, facecolor="#f59e0b", edgecolor="#0f172a", hatch="////", lw=0.9, zorder=6))
    for sign in (+1, -1):
        y0 = 125.0 if sign > 0 else -250.0
        ax.add_patch(Rectangle((230.0, y0), 30.0, 125.0, facecolor="#64748b", edgecolor="#0f172a", hatch="////", lw=0.9, zorder=6))

    ax.text(220.0, 190.0, "Extractor\n0 V", color="#0f172a", fontsize=6.4, fontweight="bold", ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#64748b", alpha=0.88, lw=0.6), zorder=7)
    ax.text(28.0, 0.0, "+1.5 kV", color="#0f172a", fontsize=6.1, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.10", facecolor="#fef3c7", edgecolor="#b45309", alpha=0.92, lw=0.5), zorder=7)
    ax.text(
        0.98, 0.96,
        r"UPPER ($+r$): Full Hybrid GPU P3M" + "\n" + r"$\theta_{95} = 20.24^\circ$ (EMI$^+$ cyan, Dimer gold, Trimer purple)",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.4, fontweight="bold", color="#0c4a6e",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#f0f9ff", edgecolor="#0284c7", lw=0.7), zorder=7,
    )
    ax.text(
        0.98, 0.04,
        r"LOWER ($-r$): PM-Only Ablation (no 3D PP)" + "\n" + r"$\theta_{95} = 3.06^\circ$ (6.61$\times$ under-predicted!)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=6.4, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#fef2f2", edgecolor="#dc2626", lw=0.7), zorder=7,
    )
    ax.set_xlim(0.0, 600.0)
    ax.set_ylim(-250.0, 250.0)
    ax.set_xlabel(r"Axial position $z$ ($\mu$m)")
    ax.set_ylabel(r"Radial position $r$ ($\mu$m)")
    ax.set_title("(e) Electrospray Cross-Section: Full P3M ($+r$) vs. PM-Only ($-r$)")

    # ---- (f) Real H100 Synthetic 0.50 m ToF Mass Spectrum ----
    ax = axes[2, 1]
    t_tof = e4["t_tof_us"]
    i_tof = e4["i_norm"]
    ax.plot(t_tof, i_tof, color="#0284c7", lw=2.1, label=r"H100 Full P3M ToF ($I_{\mathrm{sp}} = 2{,}885$ s, $\eta_p = 0.865$)")
    ax.fill_between(t_tof, 0.0, i_tof, color="#0284c7", alpha=0.10)
    ax.plot(e4_pm["t_tof_us"], e4_pm["i_norm"], color="#dc2626", lw=1.2, ls=":", alpha=0.85, label="H100 PM-Only ToF (identical mass spectrum)")

    for t_mark, dx_lbl, name, col in [
        (9.80, 0.52, "Monomer\nEMI$^+$ (111 amu)", "#0284c7"),
        (16.34, 0.32, "Dimer\n(309 amu)", "#b45309"),
        (20.92, 0.32, "Trimer\n(507 amu)", "#7e22ce"),
    ]:
        ax.axvline(t_mark, color=col, ls="--", lw=0.95, alpha=0.78)
        ax.text(t_mark + dx_lbl, 0.96, name, color=col, fontsize=6.7, va="top", fontweight="bold")

    ax.annotate(
        "Accel.-zone\nfragmentation ramp\n(52,288 decays)",
        xy=(13.1, float(np.interp(13.1, t_tof, i_tof))), xytext=(10.2, 0.30),
        fontsize=6.9, color="#0f172a", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#0f172a", lw=0.9),
    )
    ax.text(
        0.97, 0.44,
        "H100 67.0 s (5.03× vs. 24c P3M)\n"
        r"$E_{\mathrm{tip}} = 1.21\times 10^8$ V/m" + "\n"
        r"$F_{480} = 69.9\,\mu$N · 0.000% imp.",
        transform=ax.transAxes, ha="right", va="center", fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#f8fafc", edgecolor="#94a3b8", lw=0.7),
    )
    ax.set_xlim(6.0, 26.0)
    ax.set_ylim(-0.02, 1.06)
    ax.set_xlabel(r"Time of Flight at $L = 0.50\,$m ($\mu$s)")
    ax.set_ylabel(r"Normalized collector current $I/I_0$")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=6.7, framealpha=0.92)
    ax.set_title("(f) H100 Synthetic 0.50 m Time-of-Flight (ToF) Mass Spectrum")

    out_png = FIG_DIR / "fig11_penning_nozzle_electrospray.png"
    out_pdf = FIG_DIR / "fig11_penning_nozzle_electrospray.pdf"
    fig.savefig(out_png, dpi=240)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"[fig11] wrote {out_png} and {out_pdf}")


if __name__ == "__main__":
    build_fig10_nstar_git()
    build_fig11_penning_nozzle_electrospray()
