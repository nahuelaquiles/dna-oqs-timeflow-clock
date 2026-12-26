#!/usr/bin/env python3
"""
Generate publication-grade figures (PNG + SVG pairs) strictly from verified
v3.0.0 datasets in data/.

Outputs (assets/):
  - fig1_oqs_gksl_petz_and_kie.{png,svg}
  - fig2_polb_microtiming_sbs5_phase_map.{png,svg}
  - fig3_circadian_aging_clock_and_falsification.{png,svg}
  - fig4_astrodynamic_geomagnetic_cosmic_timeflow.{png,svg}
  - fig5_human_dna_circuit_rewiring.{png,svg}
  - fig6_human_8oxog_gse272366_validation.{png,svg}
  - figS1_ecoli_ltee_circuit_validation.{png,svg}
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = Path(os.environ.get("POLB_OUT_DIR", str(REPO_ROOT))).resolve()
DATA_DIR = BASE_DIR / "data"
ASSET_DIR = (BASE_DIR / "figures") if ((BASE_DIR / "figures").exists() and not (BASE_DIR / "assets").exists()) else (BASE_DIR / "assets")
ASSET_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.6,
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
    with open(DATA_DIR / "polb_oqs_master_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)
    m1 = pd.read_csv(DATA_DIR / "m1_oqs_gksl_audit.csv")
    m2_reg = pd.read_csv(DATA_DIR / "m2_polb_active_site_regimes.csv")
    m2_curve = pd.read_csv(DATA_DIR / "m2_kie_microtiming_phase_curve.csv")
    m2_grid = pd.read_csv(DATA_DIR / "m2_polb_microtiming_phase_grid.csv")
    m3_dec = pd.read_csv(DATA_DIR / "m3_circadian_decomposition.csv")
    m3_traj = pd.read_csv(DATA_DIR / "m3_aging_trajectories.csv")
    m3_pow = pd.read_csv(DATA_DIR / "m3_experimental_falsification_power.csv")
    m4_spohn = pd.read_csv(DATA_DIR / "m4_spohn_entropy_trajectory.csv")
    m4_geo = pd.read_csv(DATA_DIR / "m4_geomagnetic_ciss_coupling.csv")
    m4_env = pd.read_csv(DATA_DIR / "m4_environment_timeflow_budget.csv")
    return summary, m1, m2_reg, m2_curve, m2_grid, m3_dec, m3_traj, m3_pow, m4_spohn, m4_geo, m4_env


def make_fig1(summary, m1):
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.0), constrained_layout=False)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.90, bottom=0.17, wspace=0.31)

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
                    color=NAVY, edgecolor="#111111", lw=0.6, label="Protium κ_H (310.15 K)")
    bars_d = ax.bar(x + w / 2, m1_d["quantum_to_classical_ratio"], width=w,
                    color=TEAL, edgecolor="#111111", lw=0.6, label="Deuterium κ_D (310.15 K)")
    ax.axhline(1.0, color=SLATE, ls="--", lw=0.9, label="Classical TST limit (κ = 1)")

    for b in bars_h:
        val = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, val + 0.16, f"{val:.2f}×",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=NAVY)
    for b in bars_d:
        val = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, val + 0.16, f"{val:.2f}×",
                ha="center", va="bottom", fontsize=7.5, color=TEAL)

    for i, tc in enumerate(m1_h["T_crossover_K"]):
        ax.text(i, 9.75, f"$T_c$={tc:.0f} K", ha="center", va="center",
                fontsize=7.2, color="#333333",
                bbox=dict(boxstyle="round,pad=0.20", facecolor=LIGHT_BG, edgecolor="#CCCCCC", lw=0.6))

    ax.set_xticks(x)
    ax.set_xticklabels(sys_labels)
    ax.set_ylabel("Eckart Tunneling Factor, κ (dimensionless)")
    ax.set_ylim(0, 10.8)
    ax.set_title("A. Eckart Tunneling Enhancement (κ_H, κ_D)")
    ax.grid(axis="y", alpha=0.28, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.86), fontsize=7.4)

    # --- Panel B: H/D KIE Decomposition vs Duplex NMR Study ---
    ax = axes[1]
    w3 = 0.25
    b1 = ax.bar(x - w3, m1_h["KIE_Eckart_tunneling_only"], width=w3,
                color=TEAL, edgecolor="#111111", lw=0.6, label="Tunneling ratio (κ_H / κ_D)")
    b2 = ax.bar(x, m1_h["KIE_ZPE_reactant"], width=w3,
                color=AMBER, edgecolor="#111111", lw=0.6, label="Reactant→TS ZPE factor")
    b3 = ax.bar(x + w3, m1_h["KIE_total_TST_Eckart"], width=w3,
                color=NAVY, edgecolor="#111111", lw=0.6, label="Total TST × Eckart KIE")

    ax.axhspan(3.0, 3.6, color=CRIMSON, alpha=0.12, zorder=0)
    ax.axhline(3.5, color=CRIMSON, ls=":", lw=1.1, label="Duplex NMR ~3.5× (Rangadurai 2020)")

    for b in b3:
        val = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, val + 0.12, f"{val:.2f}×",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=NAVY)
    for b in b1:
        val = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, val + 0.08, f"{val:.2f}",
                ha="center", va="bottom", fontsize=6.8, color=TEAL)

    ax.set_xticks(x)
    ax.set_xticklabels(sys_labels)
    ax.set_ylabel("Microscopic Isotope Ratio, k_H / k_D (fold)")
    ax.set_ylim(0, 6.4)
    ax.set_title("B. H/D KIE Decomposition vs. Duplex NMR")
    ax.grid(axis="y", alpha=0.28, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=7.0)

    # --- Panel C: Timescale Separation & Exact Choi PPT Lower Bound ---
    ax = axes[2]
    polb_row = m1_h.loc["POLB_Pocket_GT_Wobble_to_Enol"]
    t_deph_s = 1.0 / float(polb_row["coherence_gap_g_LPP_s_inv"])
    t_c13_s = float(polb_row["t_coherence_1_3_ps"]) * 1e-12
    t_ppt_s = float(polb_row["t_choi_ppt_lower_bound_ps"]) * 1e-12
    tau_soj_s = float(polb_row["tau_taut_sojourn_s"])
    t_cap_fast = 1.0 / 3000.0
    t_cap_interm = 1.0 / 300.0
    t_cap_preeq = 1.0 / 15.0
    t_nick_edit = 1.0

    labels_c = [
        "GKSL dephasing\n(1 / g_LPP)",
        "Coherence 1/3\n(ln(3)/g_LPP)",
        "Choi PPT lower\nbound (t_PPT)",
        "POLB G·T enol\nsojourn (τ_soj)",
        "Kinetic-lock\ncapture (1/k_cap)",
        "Interm.-lock\ncapture (1/k_cap)",
        "Pre-eq. capture\n(1/k_cap)",
        "Post-synth. nick\nedit/ligation",
    ]
    times_s = [t_deph_s, t_c13_s, t_ppt_s, tau_soj_s, t_cap_fast, t_cap_interm, t_cap_preeq, t_nick_edit]
    colors_c = [CRIMSON, CRIMSON, "#991B1B", PURPLE, TEAL, TEAL, SLATE, AMBER]
    y_pos = np.arange(len(labels_c))
    log_t = np.log10(times_s)

    for y, lt, col in zip(y_pos, log_t, colors_c):
        ax.plot([-14, lt], [y, y], color=col, lw=2.2, alpha=0.85)
        ax.scatter([lt], [y], color=col, s=50, zorder=4, edgecolor="#111111", lw=0.6)
        if lt < -9:
            txt = f"{10**lt * 1e12:.2f} ps"
        elif lt < -2.5:
            txt = f"{10**lt * 1e3:.3f} ms"
        elif lt < 0:
            txt = f"{10**lt * 1e3:.1f} ms"
        else:
            txt = "~0.1–10 s"
        ax.text(lt + 0.35, y, txt, va="center", ha="left", fontsize=7.4, fontweight="bold", color=col)

    ax.axvspan(-14, np.log10(t_ppt_s), color=CRIMSON, alpha=0.09, zorder=0)
    ax.axvline(np.log10(t_ppt_s), color="#991B1B", ls="--", lw=0.95)
    ax.annotate(
        f"Choi PPT bound ≥ {t_ppt_s*1e12:.2f} ps\n(8 orders below τ_soj)",
        xy=(np.log10(t_ppt_s), 1.8), xytext=(-7.5, 1.3),
        fontsize=7.1, color="#991B1B", fontweight="bold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFF5F5", edgecolor="#991B1B", lw=0.75),
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.9),
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_c, fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(-14.0, 4.4)
    ax.set_xticks([-14, -12, -9, -6, -3, 0, 3])
    ax.set_xticklabels(["10⁻¹⁴", "10⁻¹²\n(ps)", "10⁻⁹\n(ns)", "10⁻⁶\n(µs)", "10⁻³\n(ms)", "10⁰\n(s)", "10³"])
    ax.set_xlabel("Characteristic Timescale (seconds, log₁₀)")
    ax.set_title("C. Open-Quantum Timescale Separation")
    ax.grid(axis="x", alpha=0.28, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for ext in ("png", "svg"):
        fig.savefig(ASSET_DIR / f"fig1_oqs_gksl_petz_and_kie.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig2(summary, m2_reg, m2_curve, m2_grid):
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.6), constrained_layout=False)
    fig.subplots_adjust(left=0.065, right=0.935, top=0.90, bottom=0.15, wspace=0.36)

    # --- Panel A: Exact Absorbing-Chain KIE Curve (Both Varying & Fixed k_off) ---
    ax = axes[0]
    x = m2_curve["k_cap_over_k_r"].values
    ax.plot(x, m2_curve["KIE_taut_pure_kin"], color=TEAL, ls="--", lw=1.9,
            label="Tautomer channel KIE (varying k_off)")
    ax.plot(x, m2_curve["KIE_tot_fixed_koff100"], color=AMBER, ls="-.", lw=1.9,
            label="Total POLB KIE (strictly fixed k_off = 100 s⁻¹)")
    ax.plot(x, m2_curve["KIE_tot_pure_kin"], color=NAVY, ls="-", lw=2.3,
            label="Total POLB KIE (k_off=100+1800x/(1+x); 1.986× at x=1)")
    ax.axhline(1.0, color=SLATE, ls=":", lw=1.0, label="Cancellation limit (KIE = 1.0)")

    reg_short = ["Pre-eq.\n(k_off=100)", "Interm. lock\n(k_off=800)", "Kinetic lock\n(k_off=3000)"]
    reg_cols = [SLATE, AMBER, CRIMSON]
    offsets = [(0.008, 1.15), (0.042, 1.48), (0.34, 2.02)]
    for idx, row in m2_reg.iterrows():
        rx = float(row["k_cap_over_k_r"])
        ry = float(row["KIE_tot_pure_kin"])
        ax.axvline(rx, color=reg_cols[idx], ls="-.", lw=0.85, alpha=0.55)
        ax.scatter([rx], [ry], color=reg_cols[idx], s=64, zorder=5, edgecolor="#111111", lw=0.7)
        tx, ty = offsets[idx]
        ax.annotate(
            f"{reg_short[idx]}\nKIE={ry:.3f}×",
            xy=(rx, ry), xytext=(tx, ty),
            fontsize=7.3, fontweight="bold", color=reg_cols[idx],
            arrowprops=dict(arrowstyle="->", color=reg_cols[idx], lw=0.9),
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=reg_cols[idx], lw=0.7),
        )

    ax.set_xscale("log")
    ax.set_xlim(1e-3, 12.0)
    ax.set_ylim(0.90, 3.85)
    ax.set_xlabel("Active-Site Kinetic Capture Ratio, k_cap / k_r (dimensionless)")
    ax.set_ylabel("Observable D₂O Kinetic Isotope Effect (fold)")
    ax.set_title("A. Absorbing-Chain KIE Attenuation Curve")
    ax.grid(True, which="major", alpha=0.28, lw=0.6)
    ax.spines["top"].set_visible(False)

    ax2 = ax.twinx()
    ax2.plot(x, m2_curve["tautomer_share"] * 100.0, color=PURPLE, ls=":", lw=1.6, alpha=0.9,
             label="Tautomer share of POLB errors (%)")
    ax2.set_ylabel("Tautomer Share of POLB Errors (%)", color=PURPLE)
    ax2.tick_params(axis="y", labelcolor=PURPLE)
    ax2.set_ylim(0, 112)
    ax2.spines["top"].set_visible(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.9, framealpha=0.96)

    # --- Panel B: Conditional Rate-Budget Phase Map (Relative to 14.5/yr SBS5 Ref) ---
    ax = axes[1]
    piv = m2_grid.pivot(index="k_lig_mis_over_k_edit", columns="N_BER_per_day",
                        values="ratio_vs_neuron_SBS5_total") * 100.0
    X_vals = piv.columns.values.astype(float)
    Y_vals = piv.index.values.astype(float)
    Z = piv.values

    cmap = LinearSegmentedColormap.from_list(
        "sbs5_map", ["#F7FBFF", "#C6DBEF", "#6BAED6", "#2171B5", "#084594", "#7F0000"]
    )
    pcm = ax.pcolormesh(X_vals / 1000.0, Y_vals, np.clip(Z, 0, 150),
                        shading="gouraud", cmap=cmap, vmin=0, vmax=120, rasterized=True)
    cbar = fig.colorbar(pcm, ax=ax, pad=0.025, fraction=0.048)
    cbar.set_label("Modeled POLB Rate / Published SBS5 (% of 14.5/yr)", fontsize=8.4)

    cs_10 = ax.contour(X_vals / 1000.0, Y_vals, Z, levels=[10.0],
                       colors=[NAVY], linewidths=[1.3], linestyles=["--"])
    ax.clabel(cs_10, fmt={10.0: "10%"}, inline=True, fontsize=8.0)
    cs_45 = ax.contour(X_vals / 1000.0, Y_vals, Z, levels=[45.0],
                       colors=["#FFD700"], linewidths=[1.7], linestyles=["--"])
    ax.clabel(cs_45, fmt={45.0: "45%"}, inline=True, fontsize=8.2)
    ax.contour(X_vals / 1000.0, Y_vals, Z, levels=[100.0],
               colors=["#FFFFFF"], linewidths=[2.1], linestyles=["-"])

    ax.text(29.0, 0.0085, "100% Conditional Bound\n(14.5 sSNVs/yr SBS5 ref)",
            fontsize=7.5, fontweight="bold", color="#7F0000", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF5F5", edgecolor="#7F0000", alpha=0.94, lw=0.8),
            zorder=7)

    def _grid_pct(n_ber, r_le):
        sub = m2_grid[(m2_grid["N_BER_per_day"] == n_ber) & (np.isclose(m2_grid["k_lig_mis_over_k_edit"], r_le))]
        return float(sub["ratio_vs_neuron_SBS5_total"].iloc[0]) * 100.0

    hm = summary["headline_metrics"]
    low_pct = _grid_pct(10000, 0.001)
    ref_pct = float(hm["polb_ref_ratio_SBS5_total_pct"])
    oqs_pct = float(hm["polb_ref_ratio_SBS5_OQS_taut_pct"])
    high_pct = _grid_pct(20000, 0.004)
    op_points = [
        (10.0, 0.001, f"Lower corner\n({low_pct:.1f}%)", "o", "#FFFFFF", "#111111", (-12, -26)),
        (15.0, 0.002, f"Primary Ref\n({ref_pct:.1f}% total; {oqs_pct:.1f}% nested taut.)", "*", "#FFD700", "#111111", (-48, 16)),
        (20.0, 0.004, f"Upper corner\n({high_pct:.1f}%)", "D", "#FF9F1C", "#111111", (-56, 14)),
    ]
    for nx, ry, lbl, mk, fc, ec, dxy in op_points:
        ms = 140 if mk == "*" else 60
        ax.scatter([nx], [ry], marker=mk, s=ms, facecolor=fc, edgecolor=ec, lw=0.9, zorder=6)
        ax.annotate(
            lbl, xy=(nx, ry), xytext=dxy, textcoords="offset points",
            fontsize=7.3, fontweight="bold", color="#111111",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#333333", alpha=0.94, lw=0.7),
            arrowprops=dict(arrowstyle="->", color="#111111", lw=0.9),
            zorder=7,
        )

    ax.set_yscale("log")
    ax.set_xlim(5.0, 40.0)
    ax.set_ylim(5e-4, 2e-2)
    ax.set_xlabel("Neuronal Daily BER Flux, N_BER (×10³ lesions/day)")
    ax.set_ylabel("Mismatched-Nick Ligation / Editing Ratio, r_le")
    ax.set_title("B. Conditional Rate-Budget Map vs. SBS5 Ref")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for ext in ("png", "svg"):
        fig.savefig(ASSET_DIR / f"fig2_polb_microtiming_sbs5_phase_map.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig3(summary, m3_dec, m3_traj, m3_pow):
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2), constrained_layout=False)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.90, bottom=0.18, wspace=0.36)

    # --- Panel A: 0-90 yr Total-Rate Comparator with Ganz 2024 Birth Intercepts & 95% CIs ---
    ax = axes[0]
    age = m3_traj["age_yr"].values
    ax.fill_between(age, m3_traj["cum_oligo_emp_total_ci_lo"], m3_traj["cum_oligo_emp_total_ci_hi"],
                    color=SLATE, alpha=0.14)
    ax.plot(age, m3_traj["cum_oligo_emp_total_Ganz2024_with_int"], color=SLATE, ls=":",
            lw=1.7, label="Oligodendrocytes (165+29/yr, Ganz 2024)")

    ax.fill_between(age, m3_traj["cum_neuron_emp_total_ci_lo"], m3_traj["cum_neuron_emp_total_ci_hi"],
                    color="#222222", alpha=0.15)
    ax.plot(age, m3_traj["cum_neuron_emp_total_Ganz2024_with_int"], color="#222222", ls="--",
            lw=1.9, label="Neurons empirical (107+16/yr ± 95% CI)")

    ax.plot(age, m3_traj["cum_neuron_total16_aged_with_int"], color=NAVY, ls="-",
            lw=2.2, label="Model total (107 + aged POLB + other)")

    ax.fill_between(age, m3_traj["cum_POLB_aligned"], m3_traj["cum_POLB_circadian_aging"],
                    color=AMBER, alpha=0.25)
    ax.plot(age, m3_traj["cum_POLB_circadian_aging"], color=AMBER, lw=1.9,
            label="POLB BER total (post-birth)")
    ax.plot(age, m3_traj["cum_OQS_taut_circadian_aging"], color=TEAL, lw=1.8,
            label="Nested tautomer subset")

    y90_ol = float(m3_traj["cum_oligo_emp_total_Ganz2024_with_int"].iloc[-1])
    y90_emp = float(m3_traj["cum_neuron_emp_total_Ganz2024_with_int"].iloc[-1])
    y90_mod = float(m3_traj["cum_neuron_total16_aged_with_int"].iloc[-1])
    y90_polb = float(m3_traj["cum_POLB_circadian_aging"].iloc[-1])
    y90_oqs = float(m3_traj["cum_OQS_taut_circadian_aging"].iloc[-1])
    r2 = float(summary["headline_metrics"]["neuron_clock_linear_R2"])

    ax.text(91.5, y90_ol, f"{y90_ol:.0f}", va="center", ha="left", fontsize=7.4, color=SLATE, fontweight="bold")
    ax.text(91.5, y90_mod + 110, f"{y90_mod:.0f}\n(R²={r2:.5f})", va="center", ha="left", fontsize=7.2, color=NAVY, fontweight="bold")
    ax.text(91.5, y90_emp - 95, f"{y90_emp:.0f}", va="center", ha="left", fontsize=7.4, color="#222222")
    ax.text(91.5, y90_polb + 55, f"{y90_polb:.0f}", va="center", ha="left", fontsize=7.4, color=AMBER, fontweight="bold")
    ax.text(91.5, y90_oqs - 55, f"{y90_oqs:.0f}", va="center", ha="left", fontsize=7.4, color=TEAL, fontweight="bold")

    ax.set_xlim(0, 110)
    ax.set_ylim(0, 3150)
    ax.set_xlabel("Chronological Age (years)")
    ax.set_ylabel("Cumulative Somatic SNVs per Cell (count)")
    ax.set_title("A. 0–90 yr Human Neuron Trajectory (Incl. Birth)")
    ax.grid(True, alpha=0.28, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=6.7, framealpha=0.95)

    # --- Panel B: Circadian Age-90 Decomposition (Capacity Loss vs Phase/Amp) ---
    ax = axes[1]
    dec = m3_dec.set_index("condition")
    order_dec = [
        ("Young_Aligned", "Young\nAligned"),
        ("Age90_AmpAnd4hLag_Only", "Amp+4h\nLag Only"),
        ("Flat_Arrhythmic", "Flat\nClock"),
        ("Antiphase_12h_Lag", "12h\nAntiphase"),
        ("Age90_CapacityLoss_Only", "−28% Edit\nCap. Only"),
        ("Age90_Combined", "Aged 90\nCombined"),
    ]
    vals_d = [float(dec.loc[k, "fold_vs_aligned"]) for k, _ in order_dec]
    cols_d = [NAVY, TEAL, SLATE, AMBER, "#E11D48", CRIMSON]
    xp = np.arange(len(order_dec))
    bars = ax.bar(xp, vals_d, width=0.62, color=cols_d, edgecolor="#111111", lw=0.65)
    ax.axhline(1.0, color=NAVY, ls="--", lw=0.9, alpha=0.7)

    for b, (k, _), v in zip(bars, order_dec, vals_d):
        pct = (v - 1.0) * 100.0
        lbl = "1.000×" if abs(pct) < 1e-5 else f"{v:.3f}×\n(+{pct:.1f}%)"
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, lbl,
                ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#222222")

    cap_share = float(summary["headline_metrics"]["circadian_age90_capacity_share_of_excess_pct"])
    ax.text(0.03, 0.96, f"Age-90 excess breakdown:\n• Capacity loss (−28%): {cap_share:.1f}%\n• Amp + 4h phase lag: 5.3%",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.9,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF5F5", edgecolor=CRIMSON, lw=0.7))

    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for _, lbl in order_dec], fontsize=7.3)
    ax.set_ylim(0.88, 1.37)
    ax.set_ylabel("Relative POLB Fixation Rate (fold vs. aligned)")
    ax.set_title("B. Age-90 Capacity vs. Circadian Decomposition")
    ax.grid(axis="y", alpha=0.28, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- Panel C: Experimental Falsification Power (Ideal vs Assay-Adjusted Gb) ---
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
    gb_ideal = df_p["ideal_duplex_Gb_per_arm"].values
    gb_adj = df_p["assay_adjusted_duplex_Gb_per_arm"].values
    fc_vals = df_p["fold_change"].values
    yp = np.arange(len(order_exp))
    hb = 0.34

    ax.barh(yp - hb / 2, gb_ideal, height=hb, color=NAVY, edgecolor="#111111", lw=0.6,
            label="Ideal informative opps (Gb eq.)")
    ax.barh(yp + hb / 2, gb_adj, height=hb, color=AMBER, edgecolor="#111111", lw=0.6,
            label="Assay-adjusted (f_call=0.7, 1.5× overdisp)")
    ax.axvline(1.0, color=TEAL, ls="--", lw=1.0, label="1 Gb benchtop reference")
    ax.axvline(1000.0, color=CRIMSON, ls="-.", lw=1.0, label="1 Tb plotting threshold")

    for y, gi, ga, fc in zip(yp, gb_ideal, gb_adj, fc_vals):
        g_str = f"{ga*1000:.2f} Mb" if ga < 0.1 else (f"{ga:.2f} Gb" if ga < 100 else f"{ga:,.0f} Gb")
        ax.text(ga * 1.45, y + 0.05, f"adj {g_str} ({fc:.2f}×)", va="center", ha="left",
                fontsize=7.0, fontweight="bold", color="#222222")

    ax.set_xscale("log")
    ax.set_xlim(1e-4, 3e7)
    ax.set_yticks(yp)
    ax.set_yticklabels([exp_map[k] for k in order_exp], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel("Sequencing Depth per Arm (Gb, 90% power, α = 0.01)")
    ax.set_title("C. Ideal vs. Assay-Adjusted Falsification Floors")
    ax.grid(axis="x", alpha=0.28, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=6.4, framealpha=0.96)

    for ext in ("png", "svg"):
        fig.savefig(ASSET_DIR / f"fig3_circadian_aging_clock_and_falsification.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig4(summary, m1, m4_spohn, m4_geo, m4_env):
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), constrained_layout=False)
    fig.subplots_adjust(left=0.055, right=0.955, top=0.90, bottom=0.18, wspace=0.52)

    # --- Panel A: Two-Stage Spohn GKSL Arrow (with Choi PPT Lower Bound) ---
    ax = axes[0]
    t = m4_spohn["time_s"].values
    sig = np.maximum(m4_spohn["spohn_entropy_prod_kB_per_s"].values, 1e-6)
    D_bits = m4_spohn["rel_entropy_D_bits"].values
    coh = m4_spohn["coherence_abs_rho01"].values
    polb_row = m1[(m1["system"] == "POLB_Pocket_GT_Wobble_to_Enol") & (m1["isotope"] == "H")].iloc[0]
    t_c13_s = float(polb_row["t_coherence_1_3_ps"]) * 1e-12
    t_ppt_s = float(polb_row["t_choi_ppt_lower_bound_ps"]) * 1e-12

    ax.plot(t, sig, color=CRIMSON, lw=2.1, label="Spohn σ(t) (k_B/s)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-15, 1e-2)
    ax.set_ylim(1e-2, 5e14)
    ax.axvspan(1e-15, t_ppt_s, color=CRIMSON, alpha=0.08, zorder=0)
    ax.axvline(t_c13_s, color=CRIMSON, ls=":", lw=0.95)
    ax.axvline(t_ppt_s, color="#991B1B", ls="--", lw=1.0)
    ax.text(3.5e-12, 3.0e13, f"t_1/3 = {t_c13_s*1e12:.2f} ps\nt_PPT ≥ {t_ppt_s*1e12:.2f} ps\nΔD(0→1ps)=0.469 b",
            fontsize=6.9, color="#991B1B", fontweight="bold", ha="left", va="top")
    ax.text(3.0e-8, 2.0e2, "Stage II:\nPOLB G·T\ntautomer\nrelaxation", fontsize=7.0,
            color=NAVY, fontweight="bold", ha="left", va="top")
    ax.set_xlabel("Elapsed Time in POLB Active Site (s, log₁₀)")
    ax.set_ylabel("Spohn Entropy Prod., σ_GKSL (k_B s⁻¹)", color=CRIMSON)
    ax.tick_params(axis="y", labelcolor=CRIMSON)
    ax.set_title("A. Two-Stage GKSL Spohn Thermodynamic Arrow")
    ax.grid(True, which="major", alpha=0.25, lw=0.6)
    ax.spines["top"].set_visible(False)

    ax2 = ax.twinx()
    ax2.plot(t, D_bits, color=NAVY, lw=1.9, ls="-.", label="D(ρ‖ρ_G) (bits)")
    ax2.plot(t, coh, color=TEAL, lw=1.6, ls=":", label="|ρ₀₁(t)| coherence")
    ax2.set_ylabel("D(ρ‖ρ_G) (bits) & |ρ₀₁|", color=NAVY, labelpad=6)
    ax2.tick_params(axis="y", labelcolor=NAVY)
    ax2.set_ylim(-0.04, 1.42)
    ax2.spines["top"].set_visible(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.7, framealpha=0.95)

    # --- Panel B: Orientation-Conditional CISS vs 3D Isotropic & Closed-Shell Nulls ---
    ax = axes[1]
    geo_plot_order = [
        ("Polarity_50uT_B_vs_minusB",              "50 µT polarity (75°, χ=60°)"),
        ("Hypomagnetic_0p5uT_vs_50uT",             "HMF 0.5 vs 50 µT (75°)"),
        ("ISS_LEO_40uT_vs_0p5uT",                  "ISS 40 vs 0.5 µT (75°)"),
        ("Inclination_50uT_0_vs_90deg",            "50 µT inclination (0°–90°)"),
        ("Polarity_50uT_PureSinglet_PS",           "50 µT pure singlet P_S (75°)"),
        ("Geomagnetic_Storm_500nT",                "Severe storm (+500 nT, 75°)"),
        ("Hypomagnetic_0p5uT_Isotropic_3D_Avg",    "HMF 0.5 vs 50 µT (3D iso.)"),
        ("Quiet_Sq_Diurnal_50nT",                  "Quiet Sq (+50 nT, 75°)"),
        ("Quiet_Sq_Diurnal_50nT_Isotropic_3D_Avg", "Quiet Sq (+50 nT, 3D iso.)"),
        ("Polarity_50uT_Isotropic_3D_Avg",         "50 µT polarity (3D iso. null)"),
        ("Closed_Shell_BDNA_Zeeman_Null",          "Closed-shell B-DNA Zeeman"),
    ]
    df_g = m4_geo.set_index("scenario").loc[[k for k, _ in geo_plot_order]]
    raw_g = df_g["abs_delta_Phi_f_pct_pts"].values
    vals_g = np.maximum(raw_g, 1e-14)
    lbls_g = [lbl for _, lbl in geo_plot_order]
    cols_g = [TEAL if v >= 1.0 else (AMBER if v >= 0.01 else CRIMSON) for v in raw_g]
    yg = np.arange(len(lbls_g))

    ax.barh(yg, vals_g, height=0.60, color=cols_g, edgecolor="#111111", lw=0.6)
    ax.axvline(1.0, color=TEAL, ls="--", lw=0.95, label="Oriented doorway (≥1 pp)")
    ax.axvline(0.01, color=CRIMSON, ls=":", lw=0.95, label="Null floor (<0.01 pp)")

    for y, v in zip(yg, raw_g):
        if v >= 0.01:
            txt = f"{v:.2f} pp"
        elif v >= 1e-4:
            txt = f"{v:.4f} pp"
        elif v >= 1e-6:
            txt = f"{v:.2e} pp"
        else:
            txt = "0 (num. null)"
        ax.text(max(v, 1e-13) * 1.6, y, txt, va="center", ha="left",
                fontsize=6.6, fontweight="bold", color="#222222")

    ax.set_xscale("log")
    ax.set_xlim(1e-14, 2e3)
    ax.set_yticks(yg)
    ax.set_yticklabels(lbls_g, fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlabel("Escape-Yield Shift, |ΔΦ_f| (pct pts, log₁₀)")
    ax.set_title("B. Oriented CISS vs. 3D Isotropic & Nulls")
    ax.grid(axis="x", alpha=0.25, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=6.7, framealpha=0.95)

    # --- Panel C: Absorbed-Dose Derived sSNVs vs Separate ID8 Indels (Consistent 408 km & MSL/RAD) ---
    ax = axes[2]
    env_labels = ["Deep Sea\n(4,000 m)", "Sea Level\n(0 m)", "Mountain\n(4,500 m)", "ISS LEO\n(408 km)", "Mars RAD\n(0.48 mGy/d)"]
    xe = np.arange(len(env_labels))
    w = 0.27

    t1_polb = m4_env["tier1_POLB_sSNVs_yr"].values
    t3_snv = m4_env["tier3_rad_sSNVs_yr_derived"].values
    t3_id8 = m4_env["tier3_est_ID8_indels_yr"].values
    dose_mgy = m4_env["tier3_total_ionizing_mGy_yr"].values

    ax.bar(xe - w, t1_polb, width=w, color=NAVY, edgecolor="#111111", lw=0.6, label="Tier 1: POLB (sSNVs/cell/yr)")
    b_snv = ax.bar(xe, t3_snv, width=w, color=AMBER, edgecolor="#111111", lw=0.6, label="Tier 3: Dose-derived sSNVs/yr")
    b_id8 = ax.bar(xe + w, t3_id8, width=w, color=PURPLE, edgecolor="#111111", lw=0.6, label="Tier 3: Separate ID8 indels/yr")

    for i, b in enumerate(b_snv):
        v = b.get_height()
        lbl = f"{v:.3f}" if v < 0.1 else f"{v:.2f}"
        ax.text(b.get_x() + b.get_width() / 2, v + 0.18, lbl,
                ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=AMBER)
    ax.text(0.0 - w, t1_polb[0] + 0.18, f"{t1_polb[0]:.2f}\n(inv.)", ha="center", va="bottom",
            fontsize=6.7, fontweight="bold", color=NAVY)

    ax.set_xticks(xe)
    ax.set_xticklabels(env_labels, fontsize=7.3)
    ax.set_ylim(0, 10.6)
    ax.set_ylabel("Annual Mutation Rate (events / cell / yr)")
    ax.set_title("C. Absorbed-Dose sSNVs & Separate ID8 Indels")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.spines["top"].set_visible(False)

    ax3 = ax.twinx()
    ax3.plot(xe, dose_mgy, color=CRIMSON, marker="D", markersize=4.8, lw=1.6,
             ls="--", label="Total absorbed dose (mGy/yr)")
    ax3.set_yscale("log")
    ax3.set_ylim(1e-2, 1.2e3)
    ax3.set_ylabel("Total Absorbed Dose (mGy yr⁻¹, log₁₀)", color=CRIMSON)
    ax3.tick_params(axis="y", labelcolor=CRIMSON)
    ax3.spines["top"].set_visible(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.5, framealpha=0.95)

    for ext in ("png", "svg"):
        fig.savefig(ASSET_DIR / f"fig4_astrodynamic_geomagnetic_cosmic_timeflow.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig5():
    """Main Text Figure 5: Strand-Symmetric Davies-GKSL Ablation (S0-S7d), MYC Map, Non-Local Rewiring."""
    m5_abl = pd.read_csv(DATA_DIR / "m5_external_signal_ablation_matrix.csv")
    m5_rvf = pd.read_csv(DATA_DIR / "m5_human_dna_circuits_real_vs_fake.csv").set_index("locus_id")
    m5_rew = pd.read_csv(DATA_DIR / "m5_circuit_breaker_nonlocal_rewiring.csv")
    cache = json.loads((DATA_DIR / "module5_plot_cache.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(16.6, 5.4), constrained_layout=False)
    fig.subplots_adjust(left=0.145, right=0.985, top=0.90, bottom=0.16, wspace=0.28)

    # --- Panel A: Include/Exclude External-Signal Ablation (Incl. Isotropic & Whole-Life) ---
    ax = axes[0]
    cond_order = [
        ("S1a_Circadian_Aligned_Only",      "S1a: Circadian 24h Aligned"),
        ("S1c_Circadian_Aged90_Only",       "S1c: Circadian 0–90 yr Drift"),
        ("S2a_Geomagnetic_50uT_Oriented",   "S2a: +50 µT Oriented (75°)"),
        ("S2b_Geomagnetic_PolarityFlip",    "S2b: −50 µT Oriented Flip"),
        ("S2d_Geomagnetic_50uT_Isotropic",  "S2d: 50 µT 3D Isotropic"),
        ("S3_Quiet_Sq_50nT_Null",           "S3: Quiet 50 nT Sq (Null)"),
        ("S4b_Cosmic_SeaLevel_Only",        "S4b: Sea-Level Absorbed Dose"),
        ("S5_Excluded_Neutrino_SRGR",       "S5: Neutrino + SR/GR (Null)"),
        ("S6_Full_Earth_SeaLevel",          "S6: Full Earth (Sea Level)"),
        ("S7d_ISS_1yr_WholeLife",           "S7d: ISS 1-yr Whole-Life"),
        ("S7c_Mars_1000d_WholeLife",        "S7c: Mars 1,000-d Whole-Life"),
        ("S7a_Full_ISS_LEO_AnnualRate",     "S7a: ISS 40 µT (Annualized)"),
        ("S7b_Full_Mars_GCR_AnnualRate",    "S7b: Mars GCR (Annualized)"),
    ]
    sub_real = m5_abl[m5_abl["target_id"] == "H1_MYC_Real"].set_index("condition_id")
    sub_fake = m5_abl[m5_abl["target_id"] == "H1_MYC_Dinuc_G4Free"].set_index("condition_id")
    n_g4_myc = int(m5_rvf.loc["H1_MYC_NHE_1XAV", "real_g4_sites"])

    y_pos = np.arange(len(cond_order))
    vals_real = [float(sub_real.loc[c, "rel_shift_vs_S0_pct"]) for c, _ in cond_order]
    vals_fake = [float(sub_fake.loc[c, "rel_shift_vs_S0_pct"]) for c, _ in cond_order]
    labels_y = [lbl for _, lbl in cond_order]

    h = 0.36
    colors_real = [
        TEAL, TEAL, PURPLE, PURPLE, "#9333EA", SLATE, AMBER, SLATE, NAVY, "#D97706", "#B45309", CRIMSON, CRIMSON
    ]
    ax.barh(y_pos - h / 2, vals_real, height=h, color=colors_real, edgecolor="#111111", lw=0.55,
            label=f"Real MYC 1XAV ({n_g4_myc} sym. G4 bp)")
    ax.barh(y_pos + h / 2, vals_fake, height=h, color="#D5DCE0", edgecolor="#555555", lw=0.55,
            hatch="///", label="G4-Free Dinuc Fake (0 G4 bp)")
    ax.axvline(0.0, color="#222222", lw=0.9)

    ax.set_xscale("symlog", linthresh=8.0, linscale=1.5)
    ax.set_xlim(-12, 900)
    ax.set_xticks([-5, 0, 5, 10, 30, 100, 300])
    ax.set_xticklabels(["−5", "0", "+5", "+10", "+30", "+100", "+300"], fontsize=7.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_y, fontsize=7.3)
    ax.invert_yaxis()

    for idx, (vr, vf) in enumerate(zip(vals_real, vals_fake)):
        if abs(vr) < 0.01 and abs(vf) < 0.01:
            txt = "0.00% (null)" if abs(vr) < 1e-6 else f"{vr:+.3f}% (null)"
            ax.text(0.5, idx, txt, va="center", ha="left", fontsize=6.4, color=SLATE, style="italic")
        elif vr < 0:
            ax.text(vr - 0.45, idx - h / 2, f"{vr:+.1f}%", va="center", ha="right",
                    fontsize=6.6, fontweight="bold", color=colors_real[idx])
        else:
            x_txt = max(vr, vf) * (1.16 if max(vr, vf) > 20 else 1.0) + (0.5 if max(vr, vf) <= 20 else 0.0)
            lbl_txt = f"{vr:+.1f}%" if vr >= 10 else f"{vr:+.2f}%"
            ax.text(x_txt, idx - 0.05, lbl_txt, va="center", ha="left",
                    fontsize=6.4, fontweight="bold", color=colors_real[idx])

    ax.set_xlabel("Predicted 90-yr Shift vs. S0 OFF (%, symlog)")
    ax.set_title("A. External-Signal Include/Exclude Ablation")
    ax.grid(axis="x", alpha=0.25, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.45), fontsize=6.5, framealpha=0.96)

    # --- Panel B: 60 bp MYC 1XAV Map (Showing Actual Uncoupled GC/AT-Weighted Profile) ---
    ax = axes[1]
    sites = np.arange(1, 61)
    s0_prof = np.array(cache["fig5_site_profiles"]["H1_MYC_Real__S0_All_External_OFF"])
    unc_prof = np.array(cache["fig5_site_profiles"]["H1_MYC_UncoupledNull__S0_All_External_OFF"])
    s6_prof = np.array(cache["fig5_site_profiles"]["H1_MYC_Real__S6_Full_Earth_SeaLevel"])
    s7c_prof = np.array(cache["fig5_site_profiles"]["H1_MYC_Real__S7c_Mars_1000d_WholeLife"])
    s7b_prof = np.array(cache["fig5_site_profiles"]["H1_MYC_Real__S7b_Full_Mars_GCR_AnnualRate"])
    g4_mask = np.array(cache["h1_myc_g4_mask"], dtype=bool)
    g4_idx = np.where(g4_mask)[0] + 1

    g4_sh = float(m5_rvf.loc["H1_MYC_NHE_1XAV", "real_g4_trap_share"]) * 100.0
    nobon_sh = float(m5_rvf.loc["H1_MYC_NHE_1XAV", "real_g4_trap_share_no_G4_bonus"]) * 100.0
    gcd_p = float(m5_rvf.loc["H1_MYC_NHE_1XAV", "perm_p_gc_duplex_g4_share"])
    s6_fold = float(np.sum(s6_prof) / np.sum(s0_prof))
    s7b_fold = float(np.sum(s7b_prof) / np.sum(s0_prof))

    ax.axvspan(g4_idx.min() - 0.5, g4_idx.max() + 0.5, color="#FFF3CD", alpha=0.65, zorder=0,
               label=f"Symmetric G4 mask ({g4_sh:.1f}% capture)")
    ax.plot(sites, s7b_prof, color=CRIMSON, lw=1.4, marker="o", markersize=2.3,
            label=f"S7b: Mars Annualized ({s7b_fold:.2f}× S0)")
    ax.plot(sites, s6_prof, color=NAVY, lw=1.5, marker="s", markersize=2.3,
            label=f"S6: Full Earth ({s6_fold:.2f}× S0)")
    ax.plot(sites, s0_prof, color=SLATE, lw=1.2, ls="--", label="S0: Davies–GKSL (External OFF)")
    ax.plot(sites, unc_prof, color=TEAL, lw=1.0, ls=":", label="Uncoupled (t=0, GC/AT-weighted)")
    ax.axhline(float(np.mean(s0_prof)), color="#888888", lw=0.8, ls="-.", label="S0 mean across 60 bp")

    x0_1idx = int(cache["x0_brk_1idx"])
    ax.axvline(x0_1idx, color=PURPLE, lw=1.0, ls="-.", alpha=0.8)
    y_max = float(np.max(s7b_prof)) * 1.58
    ax.annotate(f"G{x0_1idx}T", xy=(x0_1idx, y_max * 0.60), xytext=(x0_1idx - 9.5, y_max * 0.67),
                fontsize=6.9, color=PURPLE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.8))

    with open(DATA_DIR / "polb_oqs_master_summary.json", encoding="utf-8") as fh:
        _msum = json.load(fh)
    rc_err_max = float(_msum["headline_metrics"]["m5_gksl_max_rc_symmetry_err"])
    ax.text(0.015, 0.98, f"G4 trap: {g4_sh:.1f}% (no-bonus {nobon_sh:.1f}%)\nGC-duplex p={gcd_p:.4f}; max RC err={rc_err_max:.1e}",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.8,
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#CCCCCC", lw=0.7))

    ax.set_xlim(0.5, 60.5)
    ax.set_ylim(0, y_max)
    ax.set_xlabel("MYC NHE III1 Position (bp, 5' to 3')")
    ax.set_ylabel("90-yr Substitutions per 10⁶ Neurons (count / bp)")
    ax.set_title("B. MYC Spatial Map & Uncoupled Control")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", bbox_to_anchor=(0.995, 0.99), fontsize=5.7, framealpha=0.96)

    # --- Panel C: Non-Local Circuit-Breaker Rewiring (Finite Points Only; NaN Undefined) ---
    ax = axes[2]
    sub_loc = m5_rew[m5_rew["injection_mode"] == "Localized_Upstream_x19"].copy()
    sub_uni = m5_rew[m5_rew["injection_mode"] == "Uniform_WholeLocus"].copy()
    gc_loc = sub_loc[(sub_loc["P_trap_WT"] > 1e-4) & (sub_loc["rel_delta_SubG29T_pct"].notna())]
    gc_uni = sub_uni[(sub_uni["P_trap_WT"] > 1e-4) & (sub_uni["rel_delta_SubG29T_pct"].notna())]

    dist_uni = gc_uni[gc_uni["in_distal_5_30bp"]]
    dist_loc = gc_loc[gc_loc["in_distal_5_30bp"]]
    max_uni = float(dist_uni["rel_delta_SubG29T_pct"].abs().max())
    max_loc = float(dist_loc["rel_delta_SubG29T_pct"].abs().max())

    ax.axvspan(-28.5, -5.0, color=LIGHT_BG, alpha=0.85, zorder=0)
    ax.axvspan(5.0, 30.5, color=LIGHT_BG, alpha=0.85, zorder=0, label="Distal 5–30 bp windows")
    ax.axhline(0.0, color=CRIMSON, lw=1.3, ls="--", zorder=3, label="Uncoupled null (max|ΔP|=0)")
    ax.axvline(0.0, color=PURPLE, lw=1.0, ls="-.", alpha=0.8)

    ax.plot(gc_uni["dist_from_x0_bp"], np.clip(gc_uni["rel_delta_SubG29T_pct"], -105, 160), color=NAVY,
            lw=1.4, marker="o", markersize=2.9, label=f"G29T Uniform (max |ΔP/P| {max_uni:.0f}%)")
    ax.plot(gc_loc["dist_from_x0_bp"], np.clip(gc_loc["rel_delta_SubG29T_pct"], -105, 160), color=TEAL,
            lw=1.3, marker="s", markersize=2.6, label=f"G29T Upstream (max |ΔP/P| {max_loc:.0f}%)")
    ax.plot(gc_uni["dist_from_x0_bp"], np.clip(gc_uni["S6_Earth_site_rel_shift_pct"], -105, 160), color=AMBER,
            lw=1.2, ls=":", marker="^", markersize=2.5, label="G29T Earth S6 (uniform, clipped)")

    ax.set_xlim(-29.5, 31.5)
    ax.set_ylim(-112, 175)
    ax.set_xlabel("Distance from Single-Site Circuit-Breaker G29T (bp)")
    ax.set_ylabel("Predicted Site Shift ΔP/P (%, clipped at +160%)")
    ax.set_title("C. Predicted Non-Local 5–30 bp Rewiring")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=6.3, framealpha=0.96)

    for ext in ("png", "svg"):
        fig.savefig(ASSET_DIR / f"fig5_human_dna_circuit_rewiring.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig6():
    """Main Figure 6 (v3.0.0): Multi-Chromosome Human 8-oxoG-seq Benchmark (chr22 Discovery + Unseen chr21 & chr20)."""
    disc = pd.read_csv(DATA_DIR / "m6_human_8oxog_model_discrimination.csv")
    strat = pd.read_csv(DATA_DIR / "m6_human_8oxog_stratified_analysis.csv")
    cv_df = pd.read_csv(DATA_DIR / "m6_human_8oxog_sequence_cv_and_transfer.csv")
    ctx = pd.read_csv(DATA_DIR / "m6_human_8oxog_gse272366_context.csv")

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.6), constrained_layout=False)
    fig.subplots_adjust(left=0.115, right=0.98, top=0.94, bottom=0.08, wspace=0.33, hspace=0.36)

    # --- Panel A: Multi-Chromosome Zero-Refit Concordance (3/3 Exact 3-mer + Exact GC; 5 kb Block CIs) ---
    ax = axes[0, 0]
    model_labels = {
        "GT_Strand_Count": "Exploratory G+T Count",
        "Davies_GKSL": "Davies–GKSL (Glauber S4)",
        "Davies_Metropolis": "Davies–GKSL (Metropolis)",
        "Davies_UnifK": "Davies–GKSL (Unif. k_G)",
        "Davies_NoBath": "Davies–GKSL (No Bath)",
        "FullH_Gibbs": "Full-H Gibbs + Trapping",
        "RateNorm": "RateNorm (No Transport)",
        "Legacy_HakenStrobl_v1": "Legacy Haken–Strobl (v1)",
        "ClassHop_NN": "Det.-Bal. Hopping (NN)",
        "Boltzmann_Eq": "Boltzmann Eq. (∞-Range)",
    }
    model_order = list(model_labels.keys())
    y = np.arange(len(model_order))
    split_specs = [
        ("chr22_discovery", "chr22 Discovery (n=1,375; 504 bins)", NAVY, "o", -0.22),
        ("chr21_unseen",    "chr21 Unseen (n=1,268; 358 bins)",    TEAL, "s",  0.00),
        ("chr20_unseen",    "chr20 Unseen (n=1,068; 662 bins)",    AMBER, "^", +0.22),
    ]
    ax.axvline(0.50, color=CRIMSON, ls="--", lw=1.0, label="Chance (0.50)")
    for sp_id, sp_lbl, col, mk, dy in split_specs:
        sub = disc[(disc["split_id"] == sp_id) & (disc["cohort_id"] == "3of3_exact_3mer_exactGC_same5kb")].set_index("model").loc[model_order]
        est = sub["matched_concordance"].values
        lo = sub["concordance_block5kb_ci95_lo"].values
        hi = sub["concordance_block5kb_ci95_hi"].values
        ax.errorbar(
            est, y + dy, xerr=[est - lo, hi - est],
            fmt=mk, color=col, ecolor=col, elinewidth=1.2, capsize=2.2, markersize=4.4,
            label=sp_lbl,
        )
    ax.set_yticks(y)
    ax.set_yticklabels([model_labels[m] for m in model_order], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(0.45, 0.76)
    ax.set_xlabel("Matched Concordance (95% 5 kb Block-Bootstrap CI)")
    ax.set_title("A. Multi-Chromosome Zero-Refit Replication (3/3 3-mer+GC)")
    ax.grid(axis="x", alpha=0.28, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=6.7, framealpha=0.96)

    # --- Panel B: Repeat/Density Stratification (Why G+T Spikes in Repeats & Reverses in Non-Repetitive DNA) ---
    ax = axes[0, 1]
    strata_rows = [
        ("chr22_discovery",           "3of3_exact_3mer_exactGC_same5kb",         "All",            "chr22 All (3-mer+GC)"),
        ("chr22_discovery",           "3of3_exact_3mer_exactGC_same5kb",         "GT_Repeat",      "chr22 (GT)n Repeat"),
        ("chr22_discovery",           "3of3_exact_3mer_exactGC_same5kb",         "Non_Repetitive", "chr22 Non-Repetitive"),
        ("chr22_discovery",           "3of3_exact_3mer_exactGC_exactGT_same5kb", "Non_Repetitive", "chr22 Non-Rep + Exact G+T"),
        ("chr21_chr20_unseen_pooled", "3of3_exact_3mer_exactGC_same5kb",         "All",            "chr21+20 All (3-mer+GC)"),
        ("chr21_chr20_unseen_pooled", "3of3_exact_3mer_exactGC_same5kb",         "GT_Repeat",      "chr21+20 (GT)n Repeat"),
        ("chr21_chr20_unseen_pooled", "3of3_exact_3mer_exactGC_same5kb",         "Non_Repetitive", "chr21+20 Non-Repetitive"),
        ("chr21_chr20_unseen_pooled", "3of3_exact_3mer_exactGC_exactGT_same5kb", "All",            "chr21+20 All + Exact G+T"),
    ]
    ys = np.arange(len(strata_rows))
    m_specs_b = [
        ("Davies_GKSL",     "Davies–GKSL (Glauber S4)", NAVY,    "o", -0.24),
        ("ClassHop_NN",     "Det.-Bal. Hopping (NN)",   TEAL,    "s", -0.08),
        ("RateNorm",        "RateNorm (No Transport)",  AMBER,   "^", +0.08),
        ("GT_Strand_Count", "Exploratory G+T Count",    CRIMSON, "D", +0.24),
    ]
    ax.axvline(0.50, color="#666666", ls="--", lw=1.0)
    ax.axhline(3.5, color="#999999", ls=":", lw=1.0)
    for m_key, m_lbl, col, mk, dy in m_specs_b:
        ests, los, his = [], [], []
        for sp, cid, st, _ in strata_rows:
            r = strat[(strat["split_id"] == sp) & (strat["cohort_id"] == cid) & (strat["stratum"] == st) & (strat["model"] == m_key)].iloc[0]
            ests.append(float(r["matched_concordance"]))
            los.append(float(r["ci95_lo"]))
            his.append(float(r["ci95_hi"]))
        ests = np.array(ests); los = np.array(los); his = np.array(his)
        ax.errorbar(
            ests, ys + dy, xerr=[np.maximum(0.0, ests - los), np.maximum(0.0, his - ests)],
            fmt=mk, color=col, ecolor=col, elinewidth=1.15, capsize=2.1, markersize=4.3,
            label=m_lbl,
        )
    ax.set_yticks(ys)
    ax.set_yticklabels([lbl for _, _, _, lbl in strata_rows], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(0.42, 0.86)
    ax.set_xlabel("Matched Concordance (95% 5 kb Block-Bootstrap CI)")
    ax.set_title("B. Repeat Stratification & Exact G+T Matching")
    ax.grid(axis="x", alpha=0.28, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=6.7, framealpha=0.96)

    # --- Panel C: Overlap-Free 1 Mb Block CV & Frozen Cross-Chr Transfer (Incremental Test) ---
    ax = axes[1, 0]
    cv_specs = [
        ("Within_chr22_1Mb_5fold_CV_OverlapFree", "3of3_exact_3mer_exactGC_same5kb",         "All",            "chr22 CV: 3/3 3-mer+GC (All)"),
        ("Within_chr22_1Mb_5fold_CV_OverlapFree", "3of3_exact_3mer_exactGC_same5kb",         "Non_Repetitive", "chr22 CV: 3/3 3-mer+GC (Non-Rep)"),
        ("Within_chr22_1Mb_5fold_CV_OverlapFree", "2plus3_exact_3mer_exactGC_same5kb",       "All",            "chr22 CV: ≥2/3 3-mer+GC (All)"),
        ("Within_chr22_1Mb_5fold_CV_OverlapFree", "3of3_exact_3mer_exactGC_exactGT_same5kb", "All",            "chr22 CV: 3/3 Exact G+T (All)"),
        ("Frozen_chr22_to_unseen_chr21_chr20_pooled", "3of3_exact_3mer_exactGC_same5kb",         "All",            "chr22→21+20: 3/3 3-mer+GC (All)"),
        ("Frozen_chr22_to_unseen_chr21_chr20_pooled", "3of3_exact_3mer_exactGC_same5kb",         "Non_Repetitive", "chr22→21+20: 3/3 (Non-Rep)"),
        ("Frozen_chr22_to_unseen_chr21_chr20_pooled", "2plus3_exact_3mer_exactGC_same5kb",       "All",            "chr22→21+20: ≥2/3 3-mer+GC (All)"),
        ("Frozen_chr22_to_unseen_chr21_chr20_pooled", "3of3_exact_3mer_exactGC_exactGT_same5kb", "All",            "chr22→21+20: 3/3 Exact G+T (All)"),
    ]
    yc = np.arange(len(cv_specs))
    h_bar = 0.25
    dav_v, pos_v, pd_v, add_v = [], [], [], []
    for ev, cid, st, _ in cv_specs:
        r = cv_df[(cv_df["evaluation"] == ev) & (cv_df["cohort_id"] == cid) & (cv_df["stratum"] == st)].iloc[0]
        dav_v.append(float(r["zero_refit_Davies_C"]))
        pos_v.append(float(r["position_only_C"]))
        pd_v.append(float(r["position_plus_Davies_C"]))
        add_v.append(float(r["added_C_Davies_over_Position"]))

    ax.axvline(0.50, color="#666666", ls="--", lw=0.9)
    ax.axhline(3.5, color="#999999", ls=":", lw=1.0)
    ax.barh(yc - h_bar, dav_v, height=h_bar, color=TEAL, edgecolor="#111111", lw=0.5, label="Davies–GKSL (0 params)")
    ax.barh(yc,         pos_v, height=h_bar, color=SLATE, edgecolor="#111111", lw=0.5, label="Position-Only Logistic (164 params)")
    ax.barh(yc + h_bar, pd_v,  height=h_bar, color=NAVY, edgecolor="#111111", lw=0.5, label="Position + log(Davies)")

    for i, (pv, adv) in enumerate(zip(pd_v, add_v)):
        ax.text(pv + 0.008, i + 0.04, f"Δ={adv:+.4f}", va="center", ha="left", fontsize=6.8,
                fontweight="bold", color=NAVY if adv > 0 else CRIMSON)

    ax.set_yticks(yc)
    ax.set_yticklabels([lbl for _, _, _, lbl in cv_specs], fontsize=7.4)
    ax.invert_yaxis()
    ax.set_xlim(0.48, 0.92)
    ax.set_xlabel("Out-of-Sample Matched Concordance (Overlap-Free)")
    ax.set_title("C. 1 Mb CV & Frozen Cross-Chr Transfer vs. Supervised Seq.")
    ax.grid(axis="x", alpha=0.28, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, -0.15), ncol=3, fontsize=6.6, framealpha=0.96)

    # --- Panel D: Single-Unit Odds Ratio Comparison Across chr22, chr21, chr20 & Pooled ---
    ax = axes[1, 1]
    chroms_d = ["chr22", "chr21", "chr20", "chr22_21_20_pooled"]
    clbls_d = ["chr22\n(Disc.)", "chr21\n(Unseen)", "chr20\n(Unseen)", "Pooled\n(3 Chr)"]
    xd = np.arange(len(chroms_d))
    w_d = 0.25

    or_g4_d, or_53_d, or_53_t = [], [], []
    for ch in chroms_d:
        rd = ctx[(ctx["chromosome"] == ch) & (ctx["stratum"] == f"Dual_plus_2of3_{ch}")].iloc[0]
        rt = ctx[(ctx["chromosome"] == ch) & (ctx["stratum"] == f"Triple_3of3_{ch}")].iloc[0]
        or_g4_d.append(float(rd["g4_OR_vs_BG"]))
        or_53_d.append(float(rd["OR_5pGG_vs_3pGG_rel_BG"]))
        or_53_t.append(float(rt["OR_5pGG_vs_3pGG_rel_BG"]))

    b1 = ax.bar(xd - w_d, or_g4_d, width=w_d, color=CRIMSON, edgecolor="#111111", lw=0.6,
                label="G4 Motif Odds Ratio (≥2/3 vs. BG)")
    b2 = ax.bar(xd,       or_53_d, width=w_d, color=TEAL, edgecolor="#111111", lw=0.6,
                label="5'-GG / 3'-GG Polarity OR (≥2/3)")
    b3 = ax.bar(xd + w_d, or_53_t, width=w_d, color=AMBER, edgecolor="#111111", lw=0.6,
                label="5'-GG / 3'-GG Polarity OR (3/3)")
    ax.axhline(1.0, color="#222222", ls="--", lw=1.0, label="No Enrichment / Depletion (OR = 1.0)")

    for bars, col in [(b1, CRIMSON), (b2, TEAL), (b3, AMBER)]:
        for b in bars:
            v = b.get_height()
            if 0.85 <= v <= 0.99:
                ax.text(b.get_x() + b.get_width() / 2, v * 0.88, f"{v:.2f}",
                        ha="center", va="top", fontsize=6.7, fontweight="bold", color="white")
            else:
                ax.text(b.get_x() + b.get_width() / 2, v * 1.06, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=col)

    ax.set_yscale("log")
    ax.set_ylim(0.20, 3.3)
    ax.set_yticks([0.25, 0.5, 1.0, 2.0])
    ax.set_yticklabels(["0.25", "0.50", "1.00", "2.00"])
    ax.set_xticks(xd)
    ax.set_xticklabels(clbls_d, fontsize=7.8)
    ax.set_ylabel("Odds Ratio vs. Same-5kb Unhit Background (log scale)")
    ax.set_title("D. Multi-Chromosome G4 Depletion & GG Polarity Heterogeneity")
    ax.grid(axis="y", alpha=0.28, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=6.5, framealpha=0.96)

    for ext in ("png", "svg"):
        fig.savefig(ASSET_DIR / f"fig6_human_8oxog_gse272366_validation.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_figS1():
    """Supplementary Figure S1: Empirical E. coli REL606 LTEE Head-to-Head Audit & 61-bp Proximal Pairs."""
    m5_ltee = pd.read_csv(DATA_DIR / "m5_ecoli_ltee_neutral_validation.csv").set_index("stratum_id")
    m5_comp = pd.read_csv(DATA_DIR / "m5_ecoli_ltee_model_comparison.csv")
    cache = json.loads((DATA_DIR / "module5_plot_cache.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.1), constrained_layout=False)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.90, bottom=0.22, wspace=0.31)

    # --- Panel A: Head-to-Head Focal LTEE Model Comparison (Neutral G:C->T:A, n=398 vs 1,000 BG) ---
    ax = axes[0]
    m_lbls = {
        "RateNorm": "RateNorm\n(No Transport)",
        "Legacy_HakenStrobl_v1": "Legacy HS v1\n(ρ=0.998 RN)",
        "Davies_UnifK": "Davies–GKSL\n(Unif. k_G)",
        "Davies_GKSL": "Davies–GKSL\n(Glauber S4)",
        "ClassHop_NN": "Det.-Bal. NN\n(Hopping)",
    }
    comp_df = m5_comp.set_index("model").loc[list(m_lbls.keys())]
    y_m = np.arange(len(m_lbls))
    aucs = comp_df["auroc_vs_bg"].values
    cols_m = [AMBER, SLATE, TEAL, NAVY, PURPLE]
    bars = ax.barh(y_m, aucs, height=0.58, color=cols_m, edgecolor="#111111", lw=0.65)
    ax.axvline(0.50, color=CRIMSON, ls="--", lw=1.0, label="Chance (AUROC = 0.50)")
    for b, v, rho in zip(bars, aucs, comp_df["spearman_rho_vs_RateNorm"].values):
        ax.text(v + 0.005, b.get_y() + b.get_height() / 2, f"{v:.3f} (ρ={rho:.2f})",
                va="center", ha="left", fontsize=7.0, fontweight="bold", color="#222222")
    ax.set_yticks(y_m)
    ax.set_yticklabels([m_lbls[k] for k in m_lbls], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0.45, 0.78)
    ax.set_xlabel("AUROC vs. REL606 G/C Background (n=398)")
    ax.set_title("A. LTEE Fixation: Local Rates Beat Transport")
    ax.grid(axis="x", alpha=0.25, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=6.8)

    # --- Panel B: Mechanism-Stratified LTEE AUROC (Davies-GKSL vs RateNorm) ---
    ax = axes[1]
    order_keys = [
        ("LTEE_Neutral_GC_to_TA_DirectOx",      "Neutral\nG:C→T:A"),
        ("LTEE_Selected_Missense_GC_to_TA",     "Missense\nG:C→T:A"),
        ("LTEE_NonMutator_Neutral_GC",          "Non-Mut.\nNeutral G:C"),
        ("LTEE_MMRnull_Neutral_GC_to_AT",       "MMR-Null\nG:C→A:T"),
        ("LTEE_mutT_Neutral_AT_to_CG_PoolCtrl", "mutT A:T\n(Pool Ctrl*)"),
    ]
    x = np.arange(len(order_keys))
    w = 0.36
    a_dav = [float(m5_ltee.loc[k, "auroc_Davies_GKSL"]) for k, _ in order_keys]
    a_rn = [float(m5_ltee.loc[k, "auroc_RateNorm_null"]) for k, _ in order_keys]

    ax.bar(x - w / 2, a_dav, width=w, color=NAVY, edgecolor="#111111", lw=0.6, label="Davies–GKSL (KMS)")
    ax.bar(x + w / 2, a_rn, width=w, color=AMBER, edgecolor="#111111", lw=0.6, label="RateNorm (No Transport)")
    ax.axhline(0.50, color=CRIMSON, ls="--", lw=1.0, label="Chance (0.50)")
    for i, (vd, vr) in enumerate(zip(a_dav, a_rn)):
        ax.text(i - w / 2, vd + 0.012, f"{vd:.2f}", ha="center", va="bottom", fontsize=6.6, color=NAVY, fontweight="bold")
        ax.text(i + w / 2, vr + 0.012, f"{vr:.2f}", ha="center", va="bottom", fontsize=6.6, color=AMBER, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order_keys], fontsize=7.2)
    ax.set_ylim(0.35, 0.78)
    ax.set_ylabel("AUROC vs. Base-Matched REL606 Background")
    ax.set_title("B. Five LTEE Strata (Davies vs. RateNorm)")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=6.8)

    # --- Panel C: Common 61-bp Proximal LTEE Pairs (All 318 Pairs; Predicted Shift) ---
    ax = axes[2]
    prox = cache["prox_pairs_summary"]
    shifts = np.asarray(prox["shifts_abs"], dtype=float)
    med_s = float(prox["median_abs_shift_pct"])
    mean_s = float(prox["mean_abs_shift_pct"])
    n_tot = int(prox["total_pairs"])
    t_ord = prox["temporal_order_counts"]

    clip_hi = 30.0
    bins = np.linspace(0.0, clip_hi, 21)
    ax.hist(np.clip(shifts, 0.0, clip_hi), bins=bins, color=PURPLE, alpha=0.78,
            edgecolor="#111111", lw=0.6, label=f"All 5–30 bp pairs (n={n_tot}, 61 bp; >30% in last bin)")
    ax.axvline(0.0, color=CRIMSON, lw=1.3, ls="--", label="Uncoupled null (t=0): 0.00%")
    ax.axvline(med_s, color=NAVY, lw=1.5, ls="-", label=f"Median |ΔP/P| = {med_s:.2f}%")
    ax.axvline(mean_s, color=AMBER, lw=1.4, ls=":", label=f"Mean |ΔP/P| = {mean_s:.2f}%")

    ax.text(0.97, 0.56,
            f"Temporal first-detection audit:\nLeft earlier: {t_ord['p1_earlier']} | Later: {t_ord['p1_later']} | Tied: {t_ord['tied']}\n(Position order ≠ event order)",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.5,
            bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFF5F5", edgecolor=CRIMSON, lw=0.7))

    ax.set_xlabel("Predicted Counterfactual Shift |ΔP/P| (%, clipped at 30%)")
    ax.set_ylabel("Proximal LTEE Mutation Pairs (count)")
    ax.set_title("C. Predicted 61-bp LTEE Pair Shifts (n=318)")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=6.2, framealpha=0.95)

    for ext in ("png", "svg"):
        fig.savefig(ASSET_DIR / f"figS1_ecoli_ltee_circuit_validation.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    summary, m1, m2_reg, m2_curve, m2_grid, m3_dec, m3_traj, m3_pow, m4_spohn, m4_geo, m4_env = load_data()
    make_fig1(summary, m1)
    make_fig2(summary, m2_reg, m2_curve, m2_grid)
    make_fig3(summary, m3_dec, m3_traj, m3_pow)
    make_fig4(summary, m1, m4_spohn, m4_geo, m4_env)
    make_fig5()
    make_fig6()
    make_figS1()
    print("Successfully generated all 7 PNG + SVG figure pairs (Figs 1-6, S1) in:", ASSET_DIR)
    for p in sorted(ASSET_DIR.glob("fig*")):
        print(f"  {p.name}: {p.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
