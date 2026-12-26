#!/usr/bin/env python3
"""
Generate publication-grade figures (PNG + SVG pairs) strictly from verified
datasets in data/.
"""

import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = Path(os.environ.get("POLB_OUT_DIR", str(REPO_ROOT))).resolve()
DATA_DIR = BASE_DIR / "data"
ASSET_DIR = BASE_DIR / "figures"
ASSET_DIR.mkdir(parents=True, exist_ok=True)

# Clean publication styling
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CCCCCC",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "svg.fonttype": "none",
})

NAVY = "#1B365D"
TEAL = "#008080"
AMBER = "#D95F02"
CRIMSON = "#B2182B"
SLATE = "#5C6B73"
PURPLE = "#6A51A3"
LIGHT_BG = "#F4F6F8"


def load_data():
    with open(DATA_DIR / "polb_oqs_master_summary.json", "r") as f:
        summary = json.load(f)
    m1 = pd.read_csv(DATA_DIR / "m1_oqs_gksl_audit.csv")
    m2_reg = pd.read_csv(DATA_DIR / "m2_polb_active_site_regimes.csv")
    m2_curve = pd.read_csv(DATA_DIR / "m2_kie_microtiming_phase_curve.csv")
    m2_grid = pd.read_csv(DATA_DIR / "m2_polb_microtiming_phase_grid.csv")
    m3_traj = pd.read_csv(DATA_DIR / "m3_aging_trajectories.csv")
    m3_pow = pd.read_csv(DATA_DIR / "m3_experimental_falsification_power.csv")
    m4_spohn = pd.read_csv(DATA_DIR / "m4_spohn_entropy_trajectory.csv")
    m4_geo = pd.read_csv(DATA_DIR / "m4_geomagnetic_ciss_coupling.csv")
    m4_env = pd.read_csv(DATA_DIR / "m4_environment_timeflow_budget.csv")
    return summary, m1, m2_reg, m2_curve, m2_grid, m3_traj, m3_pow, m4_spohn, m4_geo, m4_env


def make_fig1(summary, m1):
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9), constrained_layout=False)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.83, bottom=0.17, wspace=0.30)

    sys_order = [
        "Duplex_GC_Canonical",
        "Duplex_AT_Canonical",
        "POLB_Pocket_GT_Wobble_to_Enol",
        "POLB_Pocket_Stabilized_GT_Enol",
    ]
    sys_labels = ["Duplex\nG:C", "Duplex\nA:T", "POLB\nG·T", "POLB\nG·T*"]

    m1_h = m1[m1["isotope"] == "H"].set_index("system").loc[sys_order]
    m1_d = m1[m1["isotope"] == "D"].set_index("system").loc[sys_order]

    # --- Panel A: Eckart Tunneling Enhancement (kappa_H vs kappa_D) ---
    ax = axes[0]
    x = np.arange(len(sys_order))
    w = 0.36
    bars_h = ax.bar(x - w / 2, m1_h["quantum_to_classical_ratio"], width=w,
                    color=NAVY, edgecolor="#111111", linewidth=0.6, label="Protium (H)")
    bars_d = ax.bar(x + w / 2, m1_d["quantum_to_classical_ratio"], width=w,
                    color=TEAL, edgecolor="#111111", linewidth=0.6, label="Deuterium (D)")
    ax.axhline(1.0, color=SLATE, linestyle="--", linewidth=0.9, label="Classical limit (κ = 1)")

    for b in bars_h:
        val = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, val + 0.18, f"{val:.2f}×",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=NAVY)
    for b in bars_d:
        val = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, val + 0.18, f"{val:.2f}×",
                ha="center", va="bottom", fontsize=7.8, color=TEAL)

    # Annotate crossover temperature T_c cleanly under top
    for i, tc in enumerate(m1_h["T_crossover_K"]):
        ax.text(i, 9.55, f"$T_c$={tc:.0f} K", ha="center", va="center",
                fontsize=7.3, color="#333333",
                bbox=dict(boxstyle="round,pad=0.22", facecolor=LIGHT_BG, edgecolor="#CCCCCC", lw=0.6))

    ax.set_xticks(x)
    ax.set_xticklabels(sys_labels)
    ax.set_ylabel("Eckart Tunneling Ratio, κ(310.15 K) (dimensionless)")
    ax.set_ylim(0, 10.6)
    ax.set_title("A. Quantum-to-Classical Enhancement")
    ax.grid(axis="y", alpha=0.28, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.87), fontsize=7.8)

    # --- Panel B: H/D KIE Decomposition vs NMR Reference ---
    ax = axes[1]
    w3 = 0.25
    b1 = ax.bar(x - w3, m1_h["KIE_Eckart_tunneling_only"], width=w3,
                color=TEAL, edgecolor="#111111", linewidth=0.6, label="Eckart tunneling (κH/κD)")
    b2 = ax.bar(x, m1_h["KIE_ZPE_reactant"], width=w3,
                color=AMBER, edgecolor="#111111", linewidth=0.6, label="Reactant→TS ZPE")
    b3 = ax.bar(x + w3, m1_h["KIE_total_TST_Eckart"], width=w3,
                color=NAVY, edgecolor="#111111", linewidth=0.6, label="Total TST × Eckart KIE")

    ax.axhspan(3.0, 3.6, color=CRIMSON, alpha=0.14, zorder=0)
    ax.axhline(3.5, color=CRIMSON, linestyle=":", linewidth=1.1, label="NMR G·T D2O (~3.5×)")

    for b in b3:
        val = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, val + 0.12, f"{val:.2f}×",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=NAVY)
    for b in b1:
        val = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, val + 0.08, f"{val:.2f}",
                ha="center", va="bottom", fontsize=7.0, color=TEAL)

    ax.set_xticks(x)
    ax.set_xticklabels(sys_labels)
    ax.set_ylabel("Kinetic Isotope Effect, kH / kD (fold)")
    ax.set_ylim(0, 6.2)
    ax.set_title("B. H/D Kinetic Isotope Decomposition")
    ax.grid(axis="y", alpha=0.28, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=7.4)

    # --- Panel C: Timescale Separation & Petz Collapse Hierarchy ---
    ax = axes[2]
    t_eb_s = float(m1_h.loc["POLB_Pocket_GT_Wobble_to_Enol", "t_entanglement_breaking_ps"]) * 1e-12
    t_deph_s = 1.0 / float(m1_h.loc["POLB_Pocket_GT_Wobble_to_Enol", "coherence_gap_g_LPP_s_inv"])
    tau_taut_s = float(m1_h.loc["POLB_Pocket_GT_Wobble_to_Enol", "tau_taut_s"])
    t_cap_fast = 1.0 / 3000.0
    t_cap_interm = 1.0 / 300.0
    t_cap_preeq = 1.0 / 15.0
    t_nick_edit = 1.0  # ~0.1–10 s BER nick editing window

    labels_c = [
        "GKSL dephasing\n(1/g_LPP)",
        "Petz EB collapse\n(t_EB, RoM=1.0)",
        "POLB G·T enol\nlifetime (τ_taut)",
        "Kinetic-lock\ncapture (1/k_cap)",
        "Interm.-lock\ncapture (1/k_cap)",
        "Pre-eq. capture\n(1/k_cap)",
        "Post-synth. nick\nedit/ligation",
    ]
    times_s = [t_deph_s, t_eb_s, tau_taut_s, t_cap_fast, t_cap_interm, t_cap_preeq, t_nick_edit]
    colors_c = [CRIMSON, CRIMSON, PURPLE, TEAL, TEAL, SLATE, AMBER]
    y_pos = np.arange(len(labels_c))

    ax.barh(y_pos, np.log10(times_s), left=-14, height=0.58, color="none", edgecolor="none")
    # Draw lollipop stems from -14 to log10(t)
    log_t = np.log10(times_s)
    for y, lt, col in zip(y_pos, log_t, colors_c):
        ax.plot([-14, lt], [y, y], color=col, linewidth=2.4, alpha=0.85)
        ax.scatter([lt], [y], color=col, s=55, zorder=4, edgecolor="#111111", linewidth=0.6)
        if lt < -9:
            txt = f"{10**lt * 1e12:.2f} ps"
        elif lt < -2.5:
            txt = f"{10**lt * 1e3:.2f} ms"
        elif lt < 0:
            txt = f"{10**lt * 1e3:.1f} ms"
        else:
            txt = "~0.1–10 s"
        ax.text(lt + 0.35, y, txt, va="center", ha="left", fontsize=7.7, fontweight="bold", color=col)

    ax.axvspan(-14, -12, color=CRIMSON, alpha=0.09, zorder=0)
    ax.axvline(-12, color=CRIMSON, linestyle="--", linewidth=0.95)
    ax.annotate(
        "Magic-free\nPetz collapse\n(<1 ps)",
        xy=(-12.0, 0.55), xytext=(-6.8, 0.55),
        fontsize=7.4, color=CRIMSON, fontweight="bold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF5F5", edgecolor=CRIMSON, lw=0.75),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.95),
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_c, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(-14.0, 4.2)
    ax.set_xticks([-14, -12, -9, -6, -3, 0, 3])
    ax.set_xticklabels(["10⁻¹⁴", "10⁻¹²\n(ps)", "10⁻⁹\n(ns)", "10⁻⁶\n(µs)", "10⁻³\n(ms)", "10⁰\n(s)", "10³"])
    ax.set_xlabel("Characteristic Timescale (seconds, log₁₀ scale)")
    ax.set_title("C. Magic-Free OQS Timescale Separation")
    ax.grid(axis="x", alpha=0.28, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle("Open-Quantum Proton Transfer and Petz Collapse (310.15 K)",
                 fontsize=12.5, fontweight="bold", y=0.96)

    for ext in ("png", "svg"):
        fig.savefig(ASSET_DIR / f"fig1_oqs_gksl_petz_and_kie.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig2(summary, m2_reg, m2_curve, m2_grid):
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.5), constrained_layout=False)
    fig.subplots_adjust(left=0.065, right=0.935, top=0.83, bottom=0.15, wspace=0.34)

    # --- Panel A: Micro-Timing KIE Transition Curve ---
    ax = axes[0]
    x = m2_curve["k_cap_over_k_r"].values
    ax.plot(x, m2_curve["KIE_taut_pure_kin"], color=TEAL, linestyle="--", linewidth=2.0,
            label="Tautomer channel KIE (H₂O / D₂O)")
    ax.plot(x, m2_curve["KIE_tot_pure_kin"], color=NAVY, linestyle="-", linewidth=2.4,
            label="Total POLB KIE (fixed k_off = 100 s⁻¹)")
    ax.axhline(1.0, color=SLATE, linestyle=":", linewidth=1.0, label="Cancellation limit (KIE = 1.0)")

    # Overlay calibrated regime points (co-varied k_off = 100, 800, 3000 s^-1)
    reg_short = ["Pre-eq.\n(k_off=100)", "Interm. lock\n(k_off=800)", "Kinetic lock\n(k_off=3000)"]
    reg_cols = [SLATE, AMBER, CRIMSON]
    offsets = [(0.0085, 1.15), (0.044, 1.50), (0.32, 1.98)]
    for idx, row in m2_reg.iterrows():
        rx = float(row["k_cap_over_k_r"])
        ry = float(row["KIE_tot_pure_kin"])
        ax.axvline(rx, color=reg_cols[idx], linestyle="-.", linewidth=0.9, alpha=0.65)
        ax.scatter([rx], [ry], color=reg_cols[idx], s=65, zorder=5, edgecolor="#111111", lw=0.7)
        tx, ty = offsets[idx]
        ax.annotate(
            f"{reg_short[idx]}\nKIE={ry:.2f}×",
            xy=(rx, ry), xytext=(tx, ty),
            fontsize=7.4, fontweight="bold", color=reg_cols[idx],
            arrowprops=dict(arrowstyle="->", color=reg_cols[idx], lw=0.9),
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=reg_cols[idx], lw=0.7),
        )

    ax.set_xscale("log")
    ax.set_xlim(1e-3, 12.0)
    ax.set_ylim(0.90, 3.85)
    ax.set_xlabel("Active-Site Kinetic Capture Ratio, k_cap / k_r (dimensionless)")
    ax.set_ylabel("Observable D₂O Kinetic Isotope Effect (fold)")
    ax.set_title("A. Active-Site Kinetic Trapping Unlocks D₂O KIE")
    ax.grid(True, which="major", alpha=0.28, linewidth=0.6)
    ax.spines["top"].set_visible(False)

    # Secondary axis: Tautomer share (%)
    ax2 = ax.twinx()
    ax2.plot(x, m2_curve["tautomer_share"] * 100.0, color=PURPLE, linestyle="-.", linewidth=1.45, alpha=0.88,
             label="Tautomer share of POLB errors (%)")
    ax2.set_ylabel("Tautomer Share of POLB Errors (%)", color=PURPLE)
    ax2.tick_params(axis="y", labelcolor=PURPLE)
    ax2.set_ylim(0, 108)
    ax2.spines["top"].set_visible(False)

    # Combined legend cleanly in open upper-left space
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.4, framealpha=0.96)

    # --- Panel B: 2D Neuronal SBS5 Partial-Share Phase Map ---
    ax = axes[1]
    piv = m2_grid.pivot(index="k_lig_mis_over_k_edit", columns="N_BER_per_day",
                        values="frac_of_neuron_SBS5_total") * 100.0
    X_vals = piv.columns.values.astype(float)
    Y_vals = piv.index.values.astype(float)
    Z = piv.values

    cmap = LinearSegmentedColormap.from_list(
        "sbs5_map", ["#F7FBFF", "#C6DBEF", "#6BAED6", "#2171B5", "#084594", "#7F0000"]
    )
    pcm = ax.pcolormesh(X_vals / 1000.0, Y_vals, np.clip(Z, 0, 150),
                        shading="gouraud", cmap=cmap, vmin=0, vmax=120, rasterized=True)
    cbar = fig.colorbar(pcm, ax=ax, pad=0.025, fraction=0.048)
    cbar.set_label("POLB Share of Empirical Neuron SBS5 (% of 14.5 sSNVs/yr)", fontsize=8.6)

    # Contours: 10%, 45% subtle band, and 100% Ganz 2024 empirical ceiling
    cs_10 = ax.contour(X_vals / 1000.0, Y_vals, Z, levels=[10.0],
                       colors=[NAVY], linewidths=[1.3], linestyles=["--"])
    ax.clabel(cs_10, fmt={10.0: "10%"}, inline=True, fontsize=8.0)

    cs_45 = ax.contour(X_vals / 1000.0, Y_vals, Z, levels=[45.0],
                       colors=["#FFD700"], linewidths=[1.7], linestyles=["--"])
    ax.clabel(cs_45, fmt={45.0: "45%"}, inline=True, fontsize=8.2)

    ax.contour(X_vals / 1000.0, Y_vals, Z, levels=[100.0],
               colors=["#FFFFFF"], linewidths=[2.1], linestyles=["-"])
    ax.text(29.5, 0.0085, "100% Empirical Ceiling\n(14.5 sSNVs/yr, Ganz 2024)",
            fontsize=7.6, fontweight="bold", color="#7F0000", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF5F5", edgecolor="#7F0000", alpha=0.94, lw=0.8),
            zorder=7)

    # Operating points from verified summary / grid
    def _grid_pct(n_ber, r_le):
        sub = m2_grid[(m2_grid["N_BER_per_day"] == n_ber) & (np.isclose(m2_grid["k_lig_mis_over_k_edit"], r_le))]
        return float(sub["frac_of_neuron_SBS5_total"].iloc[0]) * 100.0

    low_pct = _grid_pct(10000, 0.001)
    ref_pct = float(summary["headline_metrics"]["polb_ref_frac_SBS5_total_pct"])
    oqs_pct = float(summary["headline_metrics"]["polb_ref_frac_SBS5_OQS_taut_pct"])
    high_pct = _grid_pct(20000, 0.004)
    op_points = [
        (10.0, 0.001, f"Lower\n({low_pct:.1f}%)", "o", "#FFFFFF", "#111111", (-12, -26)),
        (15.0, 0.002, f"Primary Ref\n({ref_pct:.1f}% | OQS {oqs_pct:.1f}%)", "*", "#FFD700", "#111111", (-34, 15)),
        (20.0, 0.004, f"High-Flux\n({high_pct:.1f}%)", "D", "#FF9F1C", "#111111", (-54, 14)),
    ]
    for nx, ry, lbl, mk, fc, ec, dxy in op_points:
        ms = 140 if mk == "*" else 60
        ax.scatter([nx], [ry], marker=mk, s=ms, facecolor=fc, edgecolor=ec, linewidth=0.9, zorder=6)
        ax.annotate(
            lbl, xy=(nx, ry), xytext=dxy, textcoords="offset points",
            fontsize=7.6, fontweight="bold", color="#111111",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#333333", alpha=0.94, lw=0.7),
            arrowprops=dict(arrowstyle="->", color="#111111", lw=0.9),
            zorder=7,
        )

    ax.set_yscale("log")
    ax.set_xlim(5.0, 40.0)
    ax.set_ylim(5e-4, 2e-2)
    ax.set_xlabel("Neuronal Daily BER Flux, N_BER (×10³ lesions/day)")
    ax.set_ylabel("Mismatched-Nick Ligation / Editing Ratio, k_lig,mis / k_edit")
    ax.set_title("B. Post-Mitotic Neuron SBS5 Partial-Share Phase Map")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle("POLB Active-Site Micro-Timing and Neuronal SBS5 Map",
                 fontsize=12.5, fontweight="bold", y=0.96)

    for ext in ("png", "svg"):
        fig.savefig(ASSET_DIR / f"fig2_polb_microtiming_sbs5_phase_map.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig3(summary, m3_traj, m3_pow):
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.0), constrained_layout=False)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.83, bottom=0.16, wspace=0.35)

    # --- Panel A: 0-90 yr Post-Mitotic Human Neuron Clock Trajectories ---
    ax = axes[0]
    age = m3_traj["age_yr"].values
    ax.plot(age, m3_traj["cum_oligo_empirical_Ganz2024"], color=SLATE, linestyle=":",
            linewidth=1.8, label="Oligodendrocytes (Ganz 2024)")
    ax.plot(age, m3_traj["cum_neuron_empirical_Ganz2024"], color="#222222", linestyle="--",
            linewidth=2.0, label="Neurons empirical (Ganz 2024)")
    ax.plot(age, m3_traj["cum_neuron_total_circadian_aging"], color=NAVY, linestyle="-",
            linewidth=2.3, label="Model total neurons (circadian aging)")

    # Shaded partial share ribbons for POLB total & OQS tautomer
    ax.fill_between(age, m3_traj["cum_POLB_aligned"], m3_traj["cum_POLB_circadian_aging"],
                    color=AMBER, alpha=0.25)
    ax.plot(age, m3_traj["cum_POLB_circadian_aging"], color=AMBER, linewidth=1.9,
            label="POLB BER total (circadian aging)")
    ax.plot(age, m3_traj["cum_OQS_taut_circadian_aging"], color=TEAL, linewidth=1.9,
            label="OQS tautomer channel (subset)")

    # End-point annotations at age 90
    y90_ol = float(m3_traj["cum_oligo_empirical_Ganz2024"].iloc[-1])
    y90_emp = float(m3_traj["cum_neuron_empirical_Ganz2024"].iloc[-1])
    y90_mod = float(m3_traj["cum_neuron_total_circadian_aging"].iloc[-1])
    y90_polb = float(m3_traj["cum_POLB_circadian_aging"].iloc[-1])
    y90_oqs = float(m3_traj["cum_OQS_taut_circadian_aging"].iloc[-1])
    r2 = float(summary["headline_metrics"]["neuron_clock_linear_R2"])

    ax.text(91.5, y90_ol, f"{y90_ol:.0f}", va="center", ha="left", fontsize=7.6, color=SLATE, fontweight="bold")
    ax.text(91.5, y90_mod + 65, f"{y90_mod:.0f}\n(R²={r2:.5f})", va="center", ha="left", fontsize=7.4, color=NAVY, fontweight="bold")
    ax.text(91.5, y90_emp - 70, f"{y90_emp:.0f}", va="center", ha="left", fontsize=7.6, color="#222222")
    ax.text(91.5, y90_polb + 30, f"{y90_polb:.0f}", va="center", ha="left", fontsize=7.6, color=AMBER, fontweight="bold")
    ax.text(91.5, y90_oqs - 30, f"{y90_oqs:.0f}", va="center", ha="left", fontsize=7.6, color=TEAL, fontweight="bold")

    ax.set_xlim(0, 108)
    ax.set_ylim(0, 2550)
    ax.set_xlabel("Chronological Age (years)")
    ax.set_ylabel("Cumulative Somatic SNVs per Cell (count)")
    ax.set_title("A. 0–90 yr Human Neuron Aging Clock")
    ax.grid(True, alpha=0.28, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=7.4, framealpha=0.94)

    # --- Panel B: Circadian Repair-Latency Gating Fold-Change ---
    ax = axes[1]
    hm = summary["headline_metrics"]
    circ_labels = ["Young\nAligned\n(0 h lag)", "Arrhythmic\nFlat Clock\n(a_R = 0)", "Antiphase\nDisruption\n(12 h lag)", "Aged 90 yr\n(4 h lag +\n−28% edit)"]
    circ_vals = [
        1.000,
        float(hm["circadian_flat_vs_aligned"]),
        float(hm["circadian_antiphase_vs_aligned"]),
        float(hm["circadian_aged90_vs_aligned"]),
    ]
    circ_cols = [NAVY, SLATE, AMBER, CRIMSON]
    xp = np.arange(len(circ_labels))
    bars = ax.bar(xp, circ_vals, width=0.56, color=circ_cols, edgecolor="#111111", linewidth=0.7)
    ax.axhline(1.0, color=NAVY, linestyle="--", linewidth=0.9, alpha=0.7)

    for b, v in zip(bars, circ_vals):
        pct = (v - 1.0) * 100.0
        lbl = "1.000×\n(Ref)" if abs(pct) < 1e-6 else f"{v:.3f}×\n(+{pct:.1f}%)"
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, lbl,
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#222222")

    ax.set_xticks(xp)
    ax.set_xticklabels(circ_labels, fontsize=8.0)
    ax.set_ylim(0.85, 1.38)
    ax.set_ylabel("Relative POLB Mutation Fixation, P_fix / P_fix,aligned (fold)")
    ax.set_title("B. Circadian Repair-Latency Gating")
    ax.grid(axis="y", alpha=0.28, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- Panel C: Experimental Falsification Duplex-Seq Floors ---
    ax = axes[2]
    exp_map = {
        "ExpA3_CellFree_POLB_KineticLock_H2O_vs_D2O": "Cell-free POLB\nKinetic lock (D₂O)",
        "ExpA2_CellFree_POLB_IntermLock_H2O_vs_D2O": "Cell-free POLB\nInterm. lock (D₂O)",
        "ExpA1_CellFree_POLB_PreEq_Null": "Cell-free POLB\nPre-eq. null (D₂O)",
        "ExpB2_G0_Neurons_100d_4x_POLB_Escape": "G₀ neurons 100 d\n(4× POLB/edit)",
        "ExpB1_G0_Neurons_1yr_CircadianAntiphase": "G₀ neurons 1 yr\n(antiphase clock)",
    }
    order_exp = list(exp_map.keys())
    df_p = m3_pow.set_index("experiment").loc[order_exp]
    gb_vals = df_p["duplex_Gb_per_arm"].values
    fc_vals = df_p["fold_change"].values
    feas = df_p["feasible_under_1Tb"].values
    bar_cols = [TEAL if g < 1.0 else (AMBER if f else CRIMSON) for g, f in zip(gb_vals, feas)]
    yp = np.arange(len(order_exp))

    ax.barh(yp, gb_vals, height=0.56, color=bar_cols, edgecolor="#111111", linewidth=0.7)
    ax.axvline(1.0, color=TEAL, linestyle="--", linewidth=1.0, label="Benchtop sub-Gb (<1 Gb)")
    ax.axvline(1000.0, color=CRIMSON, linestyle="-.", linewidth=1.1, label="1 Tb practical ceiling")

    for y, g, fc in zip(yp, gb_vals, fc_vals):
        g_str = f"{g*1000:.2f} Mb" if g < 0.01 else (f"{g:.2f} Gb" if g < 100 else f"{g:,.0f} Gb")
        ax.text(g * 1.45, y, f"{g_str} ({fc:.2f}×)", va="center", ha="left",
                fontsize=7.6, fontweight="bold", color="#222222")

    ax.set_xscale("log")
    ax.set_xlim(1e-4, 3e6)
    ax.set_yticks(yp)
    ax.set_yticklabels([exp_map[k] for k in order_exp], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlabel("Required Duplex Depth per Arm (Gb, 90% power, α = 0.01)")
    ax.set_title("C. Finite-Observer Falsification Floors")
    ax.grid(axis="x", alpha=0.28, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=7.3, framealpha=0.95)

    fig.suptitle("Circadian Neuronal Aging Clock and Falsification Power",
                 fontsize=12.5, fontweight="bold", y=0.96)

    for ext in ("png", "svg"):
        fig.savefig(ASSET_DIR / f"fig3_circadian_aging_clock_and_falsification.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig4(summary, m1, m4_spohn, m4_geo, m4_env):
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2), constrained_layout=False)
    fig.subplots_adjust(left=0.05, right=0.955, top=0.83, bottom=0.16, wspace=0.56)

    # --- Panel A: Exact Two-Stage Spohn GKSL Thermodynamic Arrow ---
    ax = axes[0]
    t = m4_spohn["time_s"].values
    sig = np.maximum(m4_spohn["spohn_entropy_prod_kB_per_s"].values, 1e-6)
    D_bits = m4_spohn["rel_entropy_D_bits"].values
    coh = m4_spohn["coherence_abs_rho01"].values
    t_eb_polb_ps = float(
        m1[(m1["system"] == "POLB_Pocket_GT_Wobble_to_Enol") & (m1["isotope"] == "H")]["t_entanglement_breaking_ps"].iloc[0]
    )
    t_eb_polb_s = t_eb_polb_ps * 1e-12

    ax.plot(t, sig, color=CRIMSON, linewidth=2.2, label="Spohn σ(t) (kB/s)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-15, 1e-2)
    ax.set_ylim(1e-2, 5e14)
    ax.axvspan(1e-15, 1e-12, color=CRIMSON, alpha=0.08, zorder=0)
    ax.axvline(t_eb_polb_s, color=CRIMSON, linestyle="--", linewidth=0.95)
    ax.text(2.2e-13, 2.5e13, f"Stage I:\nPetz dephasing\n(t_EB = {t_eb_polb_ps:.2f} ps)", fontsize=7.2,
            color=CRIMSON, fontweight="bold", ha="left", va="top")
    ax.text(3.0e-8, 1.8e2, "Stage II:\nPOLB G·T\ntautomer\nrelaxation", fontsize=7.2,
            color=NAVY, fontweight="bold", ha="left", va="top")
    ax.set_xlabel("Elapsed Time in POLB Active Site (s, log₁₀)")
    ax.set_ylabel("Spohn Entropy Prod., σ_GKSL (k_B s⁻¹)", color=CRIMSON)
    ax.tick_params(axis="y", labelcolor=CRIMSON)
    ax.set_title("A. Universal GKSL Thermodynamic Arrow")
    ax.grid(True, which="major", alpha=0.25, linewidth=0.6)
    ax.spines["top"].set_visible(False)

    ax2 = ax.twinx()
    ax2.plot(t, D_bits, color=NAVY, linewidth=2.0, linestyle="-.", label="D(ρ‖ρ_G) (bits)")
    ax2.plot(t, coh, color=TEAL, linewidth=1.7, linestyle=":", label="|ρ₀₁(t)| coherence")
    ax2.set_ylabel("D(ρ‖ρ_G) (bits) & |ρ₀₁|", color=NAVY, labelpad=6)
    ax2.tick_params(axis="y", labelcolor=NAVY)
    ax2.set_ylim(-0.04, 1.38)
    ax2.spines["top"].set_visible(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.0, framealpha=0.95)

    # --- Panel B: 50 uT CISS Geomagnetic Doorway vs Quiet Sq & Nulls ---
    ax = axes[1]
    geo_plot_order = [
        ("Polarity_50uT_B_vs_minusB",     "50 µT polarity\n(B vs −B, χ=60°)"),
        ("Inclination_50uT_0_vs_90deg",   "50 µT inclination\n(0° vs 90°)"),
        ("Hypomagnetic_0p5uT_vs_50uT",    "Hypomagnetic / Mars\n(0.5 vs 50 µT)"),
        ("Geomagnetic_Storm_500nT",       "Severe storm\n(+500 nT)"),
        ("Quiet_Sq_Diurnal_50nT",         "Quiet Sq / Bartels\n(+50 nT ripple)"),
        ("Fast_Relaxation_5ps_Control",   "Free O₂•⁻ / G•⁺\n(τ_rel = 5 ps)"),
        ("Achiral_Control_chi0_Polarity", "Achiral control\n(χ = 0°)"),
    ]
    df_g = m4_geo.set_index("scenario").loc[[k for k, _ in geo_plot_order]]
    vals_g = np.maximum(df_g["abs_delta_Phi_f_pct_pts"].values, 1e-14)
    lbls_g = [lbl for _, lbl in geo_plot_order]
    cols_g = [TEAL if v >= 1.0 else (AMBER if v >= 0.01 else CRIMSON) for v in vals_g]
    yg = np.arange(len(lbls_g))

    ax.barh(yg, vals_g, height=0.58, color=cols_g, edgecolor="#111111", linewidth=0.7)
    ax.axvline(1.0, color=TEAL, linestyle="--", linewidth=1.0, label="Detectable doorway (≥1%)")
    ax.axvline(0.01, color=CRIMSON, linestyle=":", linewidth=1.0, label="Unobservable floor (<0.01%)")

    for y, v in zip(yg, vals_g):
        if v >= 0.01:
            txt = f"{v:.2f}%"
        elif v >= 1e-4:
            txt = f"{v:.4f}%"
        else:
            txt = f"{v:.1e}%"
        ax.text(max(v, 1e-13) * 1.6, y, txt, va="center", ha="left",
                fontsize=7.4, fontweight="bold", color="#222222")

    ax.set_xscale("log")
    ax.set_xlim(1e-14, 1e3)
    ax.set_yticks(yg)
    ax.set_yticklabels(lbls_g, fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel("Escape-Yield Shift, |ΔΦ_f| (pct pts, log₁₀)")
    ax.set_title("B. 50 µT CISS Doorway vs. Quiet Sq Null")
    ax.grid(axis="x", alpha=0.25, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=7.1, framealpha=0.95)

    # --- Panel C: 5-Environment 3-Tier DNA Time-Flow Budget ---
    ax = axes[2]
    env_labels = ["Deep Sea\n(4,000 m)", "Sea Level\n(0 m)", "Mountain\n(4,500 m)", "ISS LEO\n(408 km)", "Mars GCR\n(1,000 d)"]
    xe = np.arange(len(env_labels))
    w = 0.27

    t1_sbs5 = m4_env["tier1_POLB_pct_SBS5"].values
    t1_oqs = np.full(len(env_labels), float(summary["headline_metrics"]["polb_ref_frac_SBS5_OQS_taut_pct"]))
    t3_id8 = m4_env["tier3_rad_ID8_pct"].values
    dose_mgy = m4_env["tier3_total_ionizing_mGy_yr"].values

    ax.bar(xe - w, t1_sbs5, width=w, color=NAVY, edgecolor="#111111", lw=0.6, label="Tier 1: POLB share of SBS5 (%)")
    ax.bar(xe, t1_oqs, width=w, color=TEAL, edgecolor="#111111", lw=0.6, label="Tier 1: OQS tautomer subset (%)")
    b_t3 = ax.bar(xe + w, t3_id8, width=w, color=AMBER, edgecolor="#111111", lw=0.6, label="Tier 3: Cosmic share of ID8 (%)")

    for i, b in enumerate(b_t3):
        v = b.get_height()
        lbl = f"{v:.2f}%" if v < 1.0 else f"{v:.1f}%"
        y_off = 2.0 if v < 1.0 else 1.6
        ax.text(b.get_x() + b.get_width() / 2 + (0.09 if v < 1.0 else 0.0), v + y_off, lbl,
                ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=AMBER)
    ax.text(0.0 - w, t1_sbs5[0] + 1.8, f"{t1_sbs5[0]:.1f}%\n(inv.)", ha="center", va="bottom",
            fontsize=7.0, fontweight="bold", color=NAVY)

    ax.set_xticks(xe)
    ax.set_xticklabels(env_labels, fontsize=7.6)
    ax.set_ylim(0, 98)
    ax.set_ylabel("Mutational Channel Share (% of SBS5 or ID8)")
    ax.set_title("C. Three-Tier Biosphere-to-Mars Budget")
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.spines["top"].set_visible(False)

    ax3 = ax.twinx()
    ax3.plot(xe, dose_mgy, color=CRIMSON, marker="D", markersize=5.0, linewidth=1.7,
             linestyle="--", label="Total ionizing dose (mGy/yr)")
    ax3.set_yscale("log")
    ax3.set_ylim(5e-2, 5e3)
    ax3.set_ylabel("Total Ionizing Dose (mGy yr⁻¹, log₁₀)", color=CRIMSON)
    ax3.tick_params(axis="y", labelcolor=CRIMSON)
    ax3.spines["top"].set_visible(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.8, framealpha=0.95)

    fig.suptitle("Thermodynamic Arrow, Geomagnetic CISS Doorway, and Cosmic Gradient",
                 fontsize=12.5, fontweight="bold", y=0.96)

    for ext in ("png", "svg"):
        fig.savefig(ASSET_DIR / f"fig4_astrodynamic_geomagnetic_cosmic_timeflow.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig5():
    """Main Text Figure 5: External-Signal Ablation (S0-S7), MYC 1XAV Map, Non-Local Rewiring."""
    m5_abl = pd.read_csv(DATA_DIR / "m5_external_signal_ablation_matrix.csv")
    m5_rvf = pd.read_csv(DATA_DIR / "m5_human_dna_circuits_real_vs_fake.csv").set_index("locus_id")
    m5_rew = pd.read_csv(DATA_DIR / "m5_circuit_breaker_nonlocal_rewiring.csv")
    cache = json.loads((DATA_DIR / "module5_plot_cache.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2), constrained_layout=False)
    fig.subplots_adjust(left=0.145, right=0.985, top=0.84, bottom=0.16, wspace=0.28)

    # --- Panel A: Centerpiece Include/Exclude External-Signal Ablation (S0-S7) ---
    ax = axes[0]
    cond_order = [
        ("S1a_Circadian_Aligned_Only", "S1a: Circadian 24h Aligned"),
        ("S1c_Circadian_Aged90_Only", "S1c: Circadian 0–90 yr Drift"),
        ("S2a_Geomagnetic_50uT_Only", "S2a: Geomagnetic +50 µT CISS"),
        ("S2b_Geomagnetic_PolarityFlip", "S2b: Polarity Flip −50 µT"),
        ("S3_Quiet_Sq_50nT_Null", "S3: Quiet 50 nT Sq (Null)"),
        ("S4b_Cosmic_SeaLevel_Only", "S4b: Sea-Level Cosmic"),
        ("S4c_Cosmic_HighAlt_Only", "S4c: High-Alt 4.5 km Cosmic"),
        ("S5_Excluded_Neutrino_SRGR", "S5: Neutrino + SR/GR (Null)"),
        ("S6_Full_Earth_SeaLevel", "S6: Full Earth (Sea Level)"),
        ("S7a_Full_Space_ISS_LEO", "S7a: Full Space (ISS LEO)"),
        ("S7b_Full_Space_Mars_GCR", "S7b: Full Space (Mars GCR)"),
    ]
    sub_real = m5_abl[m5_abl["target_id"] == "H1_MYC_Real"].set_index("condition_id")
    sub_fake = m5_abl[m5_abl["target_id"] == "H1_MYC_Dinuc_Fake"].set_index("condition_id")
    n_g4_myc = int(m5_rvf.loc["H1_MYC_NHE_1XAV", "real_g4_sites"])

    y_pos = np.arange(len(cond_order))
    vals_real = [float(sub_real.loc[c, "rel_shift_vs_S0_pct"]) for c, _ in cond_order]
    vals_fake = [float(sub_fake.loc[c, "rel_shift_vs_S0_pct"]) for c, _ in cond_order]
    labels_y = [lbl for _, lbl in cond_order]

    h = 0.36
    colors_real = [
        TEAL, TEAL, PURPLE, PURPLE, SLATE, AMBER, AMBER, SLATE, NAVY, CRIMSON, CRIMSON
    ]
    ax.barh(y_pos - h / 2, vals_real, height=h, color=colors_real, edgecolor="#111111", lw=0.6,
            label=f"Real MYC 1XAV ({n_g4_myc} G4 sites)")
    ax.barh(y_pos + h / 2, vals_fake, height=h, color="#D5DCE0", edgecolor="#555555", lw=0.6,
            hatch="///", label="Fake G4-Free Shuffle (0 G4)")
    ax.axvline(0.0, color="#222222", lw=0.9)

    ax.set_xscale("symlog", linthresh=12.0, linscale=1.6)
    ax.set_xlim(-13, 1500)
    ax.set_xticks([-5, 0, 5, 10, 30, 100, 300])
    ax.set_xticklabels(["−5", "0", "+5", "+10", "+30", "+100", "+300"], fontsize=7.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_y, fontsize=7.6)
    ax.invert_yaxis()

    for idx, (vr, vf) in enumerate(zip(vals_real, vals_fake)):
        if abs(vr) < 0.01 and abs(vf) < 0.01:
            txt = "0.00% (null)" if abs(vr) < 1e-6 else f"{vr:+.3f}% (null)"
            ax.text(0.6, idx, txt, va="center", ha="left", fontsize=6.7, color=SLATE, style="italic")
        elif vr < 0:
            ax.text(vr - 0.5, idx - h / 2, f"{vr:+.1f}%", va="center", ha="right",
                    fontsize=6.9, fontweight="bold", color=colors_real[idx])
        else:
            x_txt = max(vr, vf) * (1.18 if max(vr, vf) > 25 else 1.0) + (0.6 if max(vr, vf) <= 25 else 0.0)
            lbl_txt = f"{vr:+.1f}%" if vr >= 10 else f"{vr:+.2f}%"
            if idx in (2, 8, 9):
                lbl_txt += f" (fake {vf:+.1f}%)"
            ax.text(x_txt, idx - 0.05, lbl_txt, va="center", ha="left",
                    fontsize=6.5, fontweight="bold", color=colors_real[idx])

    ax.set_xlabel("90-yr Mutation Shift vs. S0 All External OFF (%, symlog)")
    ax.set_title("A. External-Signal Include/Exclude Ablation")
    ax.grid(axis="x", alpha=0.25, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.49), fontsize=6.8, framealpha=0.96)

    # --- Panel B: 60 bp MYC 1XAV Spatial Mutation Map (S0 vs S6 vs S7b) ---
    ax = axes[1]
    sites = np.arange(1, 61)
    s0_prof = np.array(cache["fig5_site_profiles"]["H1_MYC_Real__S0_All_External_OFF"])
    s6_prof = np.array(cache["fig5_site_profiles"]["H1_MYC_Real__S6_Full_Earth_SeaLevel"])
    s7_prof = np.array(cache["fig5_site_profiles"]["H1_MYC_Real__S7b_Full_Space_Mars_GCR"])
    g4_mask = np.array(cache["h1_myc_g4_mask"], dtype=bool)
    g4_idx = np.where(g4_mask)[0] + 1

    g4_sh = float(m5_rvf.loc["H1_MYC_NHE_1XAV", "real_g4_trap_share"]) * 100.0
    gcd_p = float(m5_rvf.loc["H1_MYC_NHE_1XAV", "perm_p_gc_duplex_g4_share"])
    top5_ratio = float(m5_rvf.loc["H1_MYC_NHE_1XAV", "real_top5_trap_share"]) / float(
        m5_rvf.loc["H1_MYC_NHE_1XAV", "uncoupled_null_top5"]
    )
    s7_fold = float(np.sum(s7_prof) / np.sum(s0_prof))
    s6_fold = float(np.sum(s6_prof) / np.sum(s0_prof))

    # Shade canonical G4 collector span
    ax.axvspan(g4_idx.min() - 0.5, g4_idx.max() + 0.5, color="#FFF3CD", alpha=0.65, zorder=0,
               label=f"MYC G4 collector ({g4_sh:.1f}% capture)")
    ax.plot(sites, s7_prof, color=CRIMSON, lw=1.5, marker="o", markersize=2.5,
            label=f"S7b: Full Mars GCR ({s7_fold:.2f}× S0)")
    ax.plot(sites, s6_prof, color=NAVY, lw=1.6, marker="s", markersize=2.5,
            label=f"S6: Full Earth Sea Level ({s6_fold:.2f}× S0)")
    ax.plot(sites, s0_prof, color=SLATE, lw=1.2, linestyle="--", label="S0: All External OFF (baseline)")

    # Mark uncoupled independent-site uniform baseline
    unc_mean = float(np.mean(s0_prof))
    ax.axhline(unc_mean, color="#888888", lw=0.9, linestyle=":", label="Uniform / uncoupled mean")

    # Mark break site x0 = 29 cleanly below the legend/box band
    x0_1idx = int(cache["x0_brk_1idx"])
    ax.axvline(x0_1idx, color=PURPLE, lw=1.0, linestyle="-.", alpha=0.8)
    ax.annotate(f"G{x0_1idx}T", xy=(x0_1idx, 0.56), xytext=(x0_1idx - 8.5, 0.605),
                fontsize=7.0, color=PURPLE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.8))

    ax.text(0.02, 0.97, f"G4 trap: {g4_sh:.1f}% vs. 0.0% fake\n(p={gcd_p:.4f}; Top-5: {top5_ratio:.2f}× uncoupled)",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.4,
            bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#CCCCCC", lw=0.7))

    ax.set_xlim(0.5, 60.5)
    ax.set_ylim(0, 0.80)
    ax.set_xlabel("MYC NHE III1 Position (bp, 5' to 3')")
    ax.set_ylabel("90-yr Substitutions per 10⁶ Neurons (count / bp)")
    ax.set_title("B. Spatial Hotspot Map (S0 vs. Earth vs. Mars)")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=6.4, framealpha=0.96)

    # --- Panel C: Non-Local Circuit-Breaker Rewiring (5-30 bp Distal Shift) ---
    ax = axes[2]
    sub_loc = m5_rew[m5_rew["injection_mode"] == "Localized_Upstream_x19"].copy()
    sub_uni = m5_rew[m5_rew["injection_mode"] == "Uniform_WholeLocus"].copy()
    gc_loc = sub_loc[sub_loc["P_trap_WT"] > 1e-4]
    gc_uni = sub_uni[sub_uni["P_trap_WT"] > 1e-4]

    dist_uni = gc_uni[gc_uni["in_distal_5_30bp"]]
    dist_loc = gc_loc[gc_loc["in_distal_5_30bp"]]
    max_uni = float(dist_uni["rel_delta_SubG29T_pct"].max())
    max_loc = float(dist_loc["rel_delta_SubG29T_pct"].max())
    max_s6 = float(dist_loc["S6_Earth_site_rel_shift_pct"].max())
    peak_uni_row = dist_uni.loc[dist_uni["rel_delta_SubG29T_pct"].idxmax()]

    ax.axvspan(-28.5, -5.0, color=LIGHT_BG, alpha=0.85, zorder=0)
    ax.axvspan(5.0, 30.5, color=LIGHT_BG, alpha=0.85, zorder=0, label="Distal 5–30 bp windows")
    ax.axhline(0.0, color=CRIMSON, lw=1.4, linestyle="--", zorder=3,
               label="Uncoupled (t=0): 0.00%")
    ax.axvline(0.0, color=PURPLE, lw=1.0, linestyle="-.", alpha=0.8)

    ax.plot(gc_uni["dist_from_x0_bp"], gc_uni["rel_delta_SubG29T_pct"], color=NAVY,
            lw=1.5, marker="o", markersize=3.1, label=f"G29T Uniform: +{max_uni:.1f}%")
    ax.plot(gc_loc["dist_from_x0_bp"], gc_loc["rel_delta_SubG29T_pct"], color=TEAL,
            lw=1.4, marker="s", markersize=2.8, label=f"G29T Upstream: +{max_loc:.1f}%")
    ax.plot(gc_loc["dist_from_x0_bp"], gc_loc["S6_Earth_site_rel_shift_pct"], color=AMBER,
            lw=1.3, linestyle=":", marker="^", markersize=2.7, label=f"G29T Earth S6: +{max_s6:.1f}%")

    ax.annotate("Break site G29T\n(−100.0% local)", xy=(0.5, -98.5), xytext=(8.5, -86),
                fontsize=6.9, color=PURPLE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.9))
    ax.annotate(f"Distal G-run rewiring\n(+{max_loc:.1f}% to +{max_uni:.1f}%)",
                xy=(float(peak_uni_row["dist_from_x0_bp"]), max_uni), xytext=(5.5, 31),
                fontsize=6.9, color=NAVY, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.9))

    ax.set_xlim(-29.5, 31.5)
    ax.set_ylim(-112, 46)
    ax.set_xlabel("Distance from Single-Site Circuit-Breaker G29T (bp)")
    ax.set_ylabel("Site Trapping / Mutation Shift ΔP/P (%)")
    ax.set_title("C. Non-Local 5–30 bp Circuit-Breaker Rewiring")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.01), fontsize=6.2, framealpha=0.96)

    fig.suptitle("DNA Circuit External-Signal Ablation and Non-Local Rewiring",
                 fontsize=12.5, fontweight="bold", y=0.96)

    for ext in ("png", "svg"):
        fig.savefig(ASSET_DIR / f"fig5_human_dna_circuit_rewiring.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_figS1():
    """Supplementary Figure S1: Empirical E. coli REL606 60,000-gen LTEE Validation."""
    m5_ltee = pd.read_csv(DATA_DIR / "m5_ecoli_ltee_neutral_validation.csv").set_index("stratum_id")
    cache = json.loads((DATA_DIR / "module5_plot_cache.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9), constrained_layout=False)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.83, bottom=0.21, wspace=0.28)

    # --- Panel A: Mechanism-Stratified Enrichment vs Background & Dinuc-Shuffled Flanks ---
    ax = axes[0]
    order_keys = [
        ("LTEE_Neutral_GC_to_TA_DirectOx", "Neutral G:C→T:A\n(Direct 8-oxoG"),
        ("LTEE_Selected_Missense_GC_to_TA", "Missense G:C→T:A\n(Selected"),
        ("LTEE_NonMutator_Neutral_GC", "Non-Mutator\nNeutral G:C\n("),
        ("LTEE_MMRnull_Neutral_GC_to_AT", "MMR-Null\nG:C→A:T\n("),
        ("LTEE_mutT_Neutral_AT_to_CG_PoolCtrl", "mutT A:T→C:G\n(Cytosolic Pool*"),
    ]
    order = []
    for k, prefix in order_keys:
        n_sc = int(m5_ltee.loc[k, "n_scored"])
        sep = "\n" if not prefix.endswith("(") else ""
        order.append((k, f"{prefix}{sep}n={n_sc})"))

    x = np.arange(len(order))
    w = 0.36
    r_bg = [float(m5_ltee.loc[k, "mean_ratio_vs_bg"]) for k, _ in order]
    r_sh = [float(m5_ltee.loc[k, "mean_ratio_vs_shuf"]) for k, _ in order]
    p_sh = [float(m5_ltee.loc[k, "mwu_p_vs_shuf"]) for k, _ in order]

    ax.bar(x - w / 2, r_bg, width=w, color=NAVY, edgecolor="#111111", lw=0.6,
           label="Ratio vs. REL606 genomic background")
    ax.bar(x + w / 2, r_sh, width=w, color=TEAL, edgecolor="#111111", lw=0.6,
           label="Ratio vs. local dinuc-shuffled flanks")
    ax.axhline(1.0, color=CRIMSON, linestyle="--", lw=1.0, label="Null expectation (1.00×)")

    for i, (vb, vs, ps) in enumerate(zip(r_bg, r_sh, p_sh)):
        ax.text(i - w / 2 - 0.02, vb + 0.014, f"{vb:.2f}×", ha="center", va="bottom",
                fontsize=6.8, fontweight="bold", color=NAVY)
        sig = "***" if ps < 1e-6 else ("n.s." if ps >= 0.05 else "*")
        ax.text(i + w / 2 + 0.02, vs + 0.014, f"{vs:.2f}×\n({sig})", ha="center", va="bottom",
                fontsize=6.5, fontweight="bold" if ps < 1e-6 else "normal",
                color=TEAL if ps < 1e-6 else SLATE)

    mutt_abs = float(m5_ltee.loc["LTEE_mutT_Neutral_AT_to_CG_PoolCtrl", "obs_mean_trap_norm"])
    ox_abs = float(m5_ltee.loc["LTEE_Neutral_GC_to_TA_DirectOx", "obs_mean_trap_norm"])
    ox_over_mutt = ox_abs / max(mutt_abs, 1e-30)
    ax.text(0.98, 0.72, f"*mutT A:T abs. trap = {mutt_abs:.2e}\n({ox_over_mutt:,.0f}× below G:C→T:A)",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.4, color=SLATE,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=LIGHT_BG, edgecolor="#CCCCCC", lw=0.6))

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=7.0)
    ax.set_ylim(0.76, 1.50)
    ax.set_ylabel("Mean GKSL Trapping Ratio (Observed / Control)")
    ax.set_title("A. Mechanism-Stratified LTEE Enrichment")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=6.6, framealpha=0.96)

    # --- Panel B: Empirical CDF of Normalized GKSL Score (Direct Oxidation vs MMR-Null vs BG) ---
    ax = axes[1]
    scores = cache["ltee_plot_scores"]
    gg_ox = float(m5_ltee.loc["LTEE_Neutral_GC_to_TA_DirectOx", "obs_gg_context_pct"])
    gg_bg = float(m5_ltee.loc["LTEE_Neutral_GC_to_TA_DirectOx", "bg_gg_context_pct"])
    gg_mmr = float(m5_ltee.loc["LTEE_MMRnull_Neutral_GC_to_AT", "obs_gg_context_pct"])
    for key, lbl, col, ls in [
        ("LTEE_Neutral_GC_to_TA_DirectOx", f"Neutral G:C→T:A ({gg_ox:.1f}% GG)", AMBER, "-"),
        ("BG_GC", f"REL606 G/C BG ({gg_bg:.1f}% GG)", NAVY, "--"),
        ("LTEE_MMRnull_Neutral_GC_to_AT", f"MMR-Null G:C→A:T ({gg_mmr:.1f}% GG)", SLATE, "-."),
    ]:
        arr = np.sort(np.asarray(scores[key], dtype=float))
        cdf = np.arange(1, len(arr) + 1) / len(arr)
        ax.plot(arr, cdf, color=col, linestyle=ls, lw=1.8, label=lbl)

    auroc_ox = float(m5_ltee.loc["LTEE_Neutral_GC_to_TA_DirectOx", "auroc_vs_bg"])
    p_ox = float(m5_ltee.loc["LTEE_Neutral_GC_to_TA_DirectOx", "mwu_p_vs_bg"])
    top10_ox = float(m5_ltee.loc["LTEE_Neutral_GC_to_TA_DirectOx", "top_decile_enrichment"])
    ax.text(0.97, 0.14,
            f"Direct 8-oxoG vs. BG:\nAUROC = {auroc_ox:.3f}\nTop-decile = {top10_ox:.2f}×\nMWU p = {p_ox:.2e}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.1,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF8E7", edgecolor=AMBER, lw=0.8))

    ax.set_xlim(0.2, 5.2)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Normalized GKSL Site Trapping Score, L·P_trap (dimensionless)")
    ax.set_ylabel("Empirical Cumulative Probability")
    ax.set_title("B. Empirical CDF Across REL606 Loci")
    ax.grid(alpha=0.25, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=6.5, framealpha=0.96)

    # --- Panel C: Proximal LTEE Mutation Pairs (5-30 bp Apart in Same Lineage) ---
    ax = axes[2]
    prox = cache["prox_pairs_summary"]
    shifts = np.asarray(prox["shifts_abs"], dtype=float)
    med_s = float(prox["median_abs_shift_pct"])
    mean_s = float(prox["mean_abs_shift_pct"])
    n_tot = int(prox["total_pairs"])
    n_ev = int(prox["n_evaluated"])

    bins = np.linspace(0, max(25.0, float(np.percentile(shifts, 98)) + 2.0), 22)
    ax.hist(np.clip(shifts, 0, bins[-1]), bins=bins, color=PURPLE, alpha=0.78,
            edgecolor="#111111", lw=0.6, label=f"Observed LTEE pairs (n={n_ev} of {n_tot})")
    ax.axvline(0.0, color=CRIMSON, lw=1.4, linestyle="--", label="Uncoupled null (t = 0): 0.00%")
    ax.axvline(med_s, color=NAVY, lw=1.6, linestyle="-", label=f"Median |ΔP/P| = {med_s:.2f}%")
    ax.axvline(mean_s, color=AMBER, lw=1.5, linestyle=":", label=f"Mean |ΔP/P| = {mean_s:.2f}%")

    ax.set_xlabel("Distal GKSL Trapping Shift |ΔP_trap/P_trap| (%)")
    ax.set_ylabel("Proximal LTEE Mutation Pairs (count)")
    ax.set_title("C. Observed 5–30 bp LTEE Pair Rewiring")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=7.0, framealpha=0.95)

    fig.suptitle("E. coli REL606 LTEE Empirical pi-Stack Circuit Validation",
                 fontsize=12.5, fontweight="bold", y=0.96)

    for ext in ("png", "svg"):
        fig.savefig(ASSET_DIR / f"figS1_ecoli_ltee_circuit_validation.{ext}", bbox_inches="tight")
    plt.close(fig)


def main():
    summary, m1, m2_reg, m2_curve, m2_grid, m3_traj, m3_pow, m4_spohn, m4_geo, m4_env = load_data()
    make_fig1(summary, m1)
    make_fig2(summary, m2_reg, m2_curve, m2_grid)
    make_fig3(summary, m3_traj, m3_pow)
    make_fig4(summary, m1, m4_spohn, m4_geo, m4_env)
    make_fig5()
    make_figS1()
    print("Successfully generated all 6 PNG + SVG figure pairs in:", ASSET_DIR)
    for p in sorted(ASSET_DIR.glob("fig*")):
        print(f"  {p.name}: {p.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
