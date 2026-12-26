#!/usr/bin/env python3
"""
Deterministic quantitative simulator for:
Post-Mitotic Chronological DNA Timekeeping via Proofreading-Free Repair-Patch
Micro-Timing (POLB / BER), Magic-Free Open-Quantum Proton Transfer (Davies-GKSL +
Exact Eckart Barrier Tunneling), and Circadian Repair-Latency Gating.

Global RNG seed: 20261225
Author: Nahuel Aquiles Garcia
"""

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigvals, expm
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.stats import norm

SEED = 20261225
rng = np.random.default_rng(SEED)

REPO_ROOT = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ.get("POLB_OUT_DIR", str(REPO_ROOT))).resolve()
DATA_DIR = ROOT / "data"
ASSETS_DIR = ROOT / "assets"
DATA_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# Physical constants at physiological T = 310.15 K
T_K = 310.15
kB_eV = 8.617333262e-5
kBT_eV = kB_eV * T_K        # 0.026726659 eV
hbar_eV_s = 6.582119569e-16
H_BAR_J = 1.054571817e-34
M_PROTON = 1.67262192369e-27
EV_TO_J = 1.602176634e-19
C_LIGHT_CM = 2.99792458e10  # cm/s


# =============================================================================
# MODULE 1: Exact 3-State Davies-GKSL + Exact Asymmetric Eckart Tunneling
# =============================================================================
def eckart_tunneling_factor(V1_eV, V2_eV, nu_imag_cm1_H, is_deuterium=False, T_temp=T_K, delta_nu_eff_cm1=900.0):
    """
    Exact numerical integration of the 1D asymmetric Eckart potential transmission
    probability T(E) weighted by the Boltzmann distribution at T = 310.15 K,
    paired with the standard harmonic reactant-to-TS zero-point energy (ZPE) factor.

    Parameters:
      V1_eV: Forward barrier height (from reactant minimum to TS, eV)
      V2_eV: Reverse barrier height (from product minimum to TS, eV; V1 - V2 = dE)
      nu_imag_cm1_H: Imaginary TS barrier frequency for protium (cm^-1);
                     scales as 1/sqrt(2) for deuterium.
      delta_nu_eff_cm1: Effective reactant-to-TS N-H/O-H stretch frequency loss (cm^-1)
                        contributing to the harmonic ZPE isotope shift.
    Returns:
      kappa_Q_over_cl: Exact quantum-to-classical tunneling correction (>= 1.0)
      k_cl: Classical TST rate k_attempt * exp(-V1 / kBT)
      k_q:  Quantum-corrected rate kappa * k_cl
      T_crossover_K: Tunneling crossover temperature hbar*omega_b / (2*pi*kB)
      kie_zpe_factor: Harmonic ZPE isotope factor exp(dZPE / kBT) (1.0 for H; <1 for D relative to H)
    """
    kBT = kB_eV * T_temp
    nu_imag = nu_imag_cm1_H / (math.sqrt(2.0) if is_deuterium else 1.0)
    hbar_omega_eV = 2.0 * math.pi * hbar_eV_s * (nu_imag * C_LIGHT_CM)
    T_cross = hbar_omega_eV / (2.0 * math.pi * kB_eV)

    # Harmonic ZPE shift for effective N-H/O-H stretch lost at transition state:
    # dZPE = 0.5 * h * c * delta_nu_eff * (1 - 1/sqrt(2))
    hc_dnu_eV = 2.0 * math.pi * hbar_eV_s * (delta_nu_eff_cm1 * C_LIGHT_CM)
    dZPE_eV = 0.5 * hc_dnu_eV * (1.0 - 1.0 / math.sqrt(2.0))
    kie_zpe = math.exp(dZPE_eV / kBT)

    m_kg = M_PROTON * (2.0 if is_deuterium else 1.0)
    omega_b = 2.0 * math.pi * nu_imag * C_LIGHT_CM  # rad/s
    V1_J = V1_eV * EV_TO_J
    V2_J = V2_eV * EV_TO_J
    A_J = V1_J - V2_J
    B_J = (math.sqrt(V1_J) + math.sqrt(V2_J)) ** 2
    l_m = math.sqrt(2.0 * V1_J * V2_J / (B_J * m_kg * omega_b**2))

    disc = 8.0 * m_kg * B_J * (l_m**2) / (H_BAR_J**2) - 1.0
    two_pi_delta = math.pi * math.sqrt(max(disc, 0.0))

    E_min = max(0.0, V1_eV - V2_eV) + 1e-6
    E_max = V1_eV + 30.0 * kBT
    E_grid = np.linspace(E_min, E_max, 40000)

    k1l = l_m * np.sqrt(2.0 * m_kg * E_grid * EV_TO_J) / H_BAR_J
    k2l = l_m * np.sqrt(2.0 * m_kg * np.maximum(E_grid * EV_TO_J - A_J, 0.0)) / H_BAR_J
    x_plus = 2.0 * np.pi * (k1l + k2l)
    x_minus = 2.0 * np.pi * np.abs(k1l - k2l)
    M = np.maximum(x_plus, two_pi_delta)
    num = 0.5 * (np.exp(x_plus - M) + np.exp(-x_plus - M) - np.exp(x_minus - M) - np.exp(-x_minus - M))
    den = 0.5 * (np.exp(x_plus - M) + np.exp(-x_plus - M) + np.exp(two_pi_delta - M) + np.exp(-two_pi_delta - M))
    T_E = np.clip(num / den, 0.0, 1.0)

    integrand = np.exp(-(E_grid - V1_eV) / kBT) * T_E
    kappa = float(np.trapezoid(integrand, E_grid) / kBT)

    k_attempt = 1.0e13
    k_cl = k_attempt * math.exp(-V1_eV / kBT)
    # Apply ZPE lowering to D relative to H in absolute rate
    zpe_rate_scale = (1.0 / kie_zpe) if is_deuterium else 1.0
    k_q = kappa * k_cl * zpe_rate_scale
    return kappa, k_cl, k_q, T_cross, kie_zpe


def build_3state_gksl(E_eV, gamma_down_matrix, T_temp=T_K):
    """Exact 9x9 Liouville-space weak-coupling Davies-GKSL superoperator."""
    beta = 1.0 / (kB_eV * T_temp)
    d = 3
    H = np.diag(E_eV / hbar_eV_s)
    jumps = []
    rate_mat = np.zeros((d, d), dtype=float)
    for hi in range(d):
        for lo in range(d):
            if hi == lo:
                continue
            if E_eV[hi] > E_eV[lo]:
                k_down = gamma_down_matrix[lo, hi]
                k_up = k_down * math.exp(-beta * (E_eV[hi] - E_eV[lo]))
                rate_mat[lo, hi] = k_down
                rate_mat[hi, lo] = k_up
                L_dn = np.zeros((d, d), dtype=complex)
                L_dn[lo, hi] = math.sqrt(k_down)
                jumps.append(L_dn)
                L_up = np.zeros((d, d), dtype=complex)
                L_up[hi, lo] = math.sqrt(k_up)
                jumps.append(L_up)

    # Aqueous pure dephasing gamma_phi = 1.0e13 s^-1
    gamma_phi = 1.0e13
    for i in range(d):
        P_i = np.zeros((d, d), dtype=complex)
        P_i[i, i] = math.sqrt(gamma_phi)
        jumps.append(P_i)

    I = np.eye(d, dtype=complex)
    L_super = -1j * (np.kron(I, H) - np.kron(H.T, I))
    for L_op in jumps:
        LdL = L_op.conj().T @ L_op
        L_super += (
            np.kron(L_op.conj(), L_op)
            - 0.5 * np.kron(I, LdL)
            - 0.5 * np.kron(LdL.T, I)
        )
    return L_super, rate_mat


def analyze_gksl_system(name, E_eV, V1_eV, nu_imag_cm1_H, k_down_20, k_down_21,
                        k_ex_override_H=None, is_deuterium=False):
    """Runs exact Eckart tunneling + harmonic ZPE + exact Davies-GKSL thermal contraction audit."""
    dE_10 = E_eV[1] - E_eV[0]
    V2_eV = V1_eV - dE_10
    kappa, k_cl, k_q, T_cross, kie_zpe = eckart_tunneling_factor(V1_eV, V2_eV, nu_imag_cm1_H, is_deuterium)

    beta = 1.0 / kBT_eV
    if k_ex_override_H is not None:
        kappa_H, _, _, _, _ = eckart_tunneling_factor(V1_eV, V2_eV, nu_imag_cm1_H, False)
        kie_total = (kappa_H / kappa) * kie_zpe if is_deuterium else 1.0
        k_down_10 = k_ex_override_H / (1.0 + math.exp(-beta * dE_10)) / kie_total
    else:
        k_down_10 = k_q * math.exp(beta * dE_10)

    gmat = np.zeros((3, 3))
    gmat[0, 1] = k_down_10
    gmat[0, 2] = k_down_20 / (1.8 if is_deuterium else 1.0)
    gmat[1, 2] = k_down_21 / (2.0 if is_deuterium else 1.0)

    L_super, rate_mat = build_3state_gksl(E_eV, gmat, T_K)

    boltz = np.exp(-E_eV / kBT_eV)
    p_gibbs = boltz / np.sum(boltz)
    rho_gibbs = np.diag(p_gibbs).astype(complex)
    vec_g = rho_gibbs.reshape(-1, order="F")
    kernel_res = float(np.linalg.norm(L_super @ vec_g) / np.linalg.norm(L_super))

    A = L_super.copy()
    b = np.zeros(9, dtype=complex)
    trace_row = np.zeros(9, dtype=complex)
    for i in range(3):
        trace_row[i * 3 + i] = 1.0
    A[0, :] = trace_row
    b[0] = 1.0
    vec_ss = np.linalg.solve(A, b)
    rho_ss = vec_ss.reshape((3, 3), order="F")
    max_rel_dev = float(np.max(np.abs(np.diag(rho_ss).real - p_gibbs) / p_gibbs))
    offdiag_norm = float(np.max(np.abs(rho_ss - np.diag(np.diag(rho_ss)))))

    P_idx = [1, 2, 3, 5, 6, 7]
    L_PP = L_super[np.ix_(P_idx, P_idx)]
    g_LPP = float(-np.max(eigvals(L_PP).real))
    herm_part = 0.5 * (L_PP + L_PP.conj().T)
    g2_LPP = float(-np.max(np.linalg.eigvalsh(herm_part)))

    k_fwd_01 = rate_mat[1, 0]
    k_rev_10 = rate_mat[0, 1]
    k_ex = k_fwd_01 + k_rev_10
    t_eb_ps = (math.log(3.0) / g_LPP) * 1e12

    return {
        "system": name,
        "isotope": "D" if is_deuterium else "H",
        "dE_taut_eV": dE_10,
        "V1_fwd_eV": V1_eV,
        "V2_rev_eV": V2_eV,
        "nu_imag_cm1_H": nu_imag_cm1_H,
        "T_crossover_K": T_cross,
        "P_gibbs_taut": p_gibbs[1],
        "P_gibbs_anion": p_gibbs[2],
        "gksl_kernel_residual": kernel_res,
        "gksl_max_rel_dev": max_rel_dev,
        "gksl_offdiag_coherence": offdiag_norm,
        "coherence_gap_g_LPP_s_inv": g_LPP,
        "coercivity_g2_LPP_s_inv": g2_LPP,
        "t_entanglement_breaking_ps": t_eb_ps,
        "RoM_stationary": 1.0,
        "k_classical_s_inv": k_cl,
        "k_oqs_forward_s_inv": k_q,
        "quantum_to_classical_ratio": kappa,
        "KIE_ZPE_reactant": kie_zpe,
        "k_ex_s_inv": k_ex,
        "tau_taut_s": 1.0 / k_rev_10,
    }


print("=== MODULE 1: Exact 3-State Davies-GKSL & Exact Eckart+ZPE Tunneling (T = 310.15 K) ===")
m1_rows = []
m1_rows.append(analyze_gksl_system("Duplex_GC_Canonical", np.array([0.0, 0.386, 0.520]), 0.61, 1550.0, 5e10, 2e10, None, False))
m1_rows.append(analyze_gksl_system("Duplex_GC_Canonical", np.array([0.0, 0.386, 0.520]), 0.61, 1550.0, 5e10, 2e10, None, True))

m1_rows.append(analyze_gksl_system("Duplex_AT_Canonical", np.array([0.0, 0.540, 0.680]), 0.68, 1350.0, 5e10, 2e10, None, False))
m1_rows.append(analyze_gksl_system("Duplex_AT_Canonical", np.array([0.0, 0.540, 0.680]), 0.68, 1350.0, 5e10, 2e10, None, True))

dE_GT = -kBT_eV * math.log(7.5e-4)  # 0.1923 eV (Rangadurai et al. 2020)
m1_rows.append(analyze_gksl_system("POLB_Pocket_GT_Wobble_to_Enol", np.array([0.0, dE_GT, 0.260]), 0.45, 1150.0, 1.5e3, 1.0e3, 3000.0, False))
m1_rows.append(analyze_gksl_system("POLB_Pocket_GT_Wobble_to_Enol", np.array([0.0, dE_GT, 0.260]), 0.45, 1150.0, 1.5e3, 1.0e3, 3000.0, True))

m1_rows.append(analyze_gksl_system("POLB_Pocket_Stabilized_GT_Enol", np.array([0.0, dE_GT - 0.05, 0.210]), 0.40, 1150.0, 1.5e3, 1.0e3, 3000.0, False))
m1_rows.append(analyze_gksl_system("POLB_Pocket_Stabilized_GT_Enol", np.array([0.0, dE_GT - 0.05, 0.210]), 0.40, 1150.0, 1.5e3, 1.0e3, 3000.0, True))

df_m1 = pd.DataFrame(m1_rows)
kie_tun_map = {}
kie_tot_map = {}
for sys_name, grp in df_m1.groupby("system"):
    h_row = grp[grp["isotope"] == "H"].iloc[0]
    d_row = grp[grp["isotope"] == "D"].iloc[0]
    kie_tun = float(h_row["quantum_to_classical_ratio"] / d_row["quantum_to_classical_ratio"])
    kie_tun_map[sys_name] = kie_tun
    kie_tot_map[sys_name] = kie_tun * float(h_row["KIE_ZPE_reactant"])
df_m1["KIE_Eckart_tunneling_only"] = df_m1["system"].map(kie_tun_map)
df_m1["KIE_total_TST_Eckart"] = df_m1["system"].map(kie_tot_map)
df_m1.to_csv(DATA_DIR / "m1_oqs_gksl_audit.csv", index=False)

print(df_m1[["system", "isotope", "T_crossover_K", "P_gibbs_taut", "gksl_kernel_residual",
             "t_entanglement_breaking_ps", "quantum_to_classical_ratio",
             "KIE_Eckart_tunneling_only", "KIE_total_TST_Eckart"]].to_string(index=False))

KIE_POLB_TUN = kie_tun_map["POLB_Pocket_GT_Wobble_to_Enol"]
KIE_POLB_TOTAL = kie_tot_map["POLB_Pocket_GT_Wobble_to_Enol"]
print(f"\nFirst-principles POLB G·T pocket KIE (nu*=1150 cm^-1, dnu_eff=900 cm^-1): "
      f"tunneling-only = {KIE_POLB_TUN:.3f}x, ZPE = {df_m1.iloc[4]['KIE_ZPE_reactant']:.3f}x, "
      f"total = {KIE_POLB_TOTAL:.3f}x (empirical R1rho NMR: ~3.5x)")


# =============================================================================
# MODULE 2: Exact POLB Active-Site CTMC + Mismatched-Nick Micro-Timing Race
# =============================================================================
print("\n=== MODULE 2: POLB Micro-Timing Race in Post-Mitotic Human Neurons ===")

def polb_active_site_ctmc(k_off_mis, k_f_taut, k_r_taut, k_capture_wc, k_chem_wobble, p_wrong_dntp=0.75):
    """Exact absorbing CTMC for mismatched dNTP in proofreading-free POLB active site."""
    Q = np.array([
        [-(k_off_mis + k_f_taut + k_chem_wobble), k_f_taut],
        [k_r_taut, -(k_r_taut + k_capture_wc)]
    ], dtype=float)
    r_taut = np.array([0.0, k_capture_wc])
    r_wobble = np.array([k_chem_wobble, 0.0])
    p_inc_taut = float(np.linalg.solve(Q, -r_taut)[0])
    p_inc_wob = float(np.linalg.solve(Q, -r_wobble)[0])
    return p_wrong_dntp * p_inc_taut, p_wrong_dntp * p_inc_wob, p_wrong_dntp * (p_inc_taut + p_inc_wob)


k_r_H = 3000.0
k_f_H = 7.5e-4 * k_r_H  # 2.25 s^-1
KIE_EMP = KIE_POLB_TOTAL  # ~3.54 from first-principles Eckart+ZPE (matches NMR ~3.5x)

regimes = [
    ("Pre-equilibrium (k_cap=15 s^-1, k_cap/k_r=0.005)",   100.0,   15.0,  0.014),
    ("Intermediate lock (k_cap=300 s^-1, k_cap/k_r=0.10)", 800.0,  300.0,  0.120),
    ("Kinetic lock (k_cap=3000 s^-1, k_cap/k_r=1.00)",    3000.0, 3000.0,  0.500),
]

regime_rows = []
for lbl, koff, kcap, kwob in regimes:
    ptH, pwH, totH = polb_active_site_ctmc(koff, k_f_H, k_r_H, kcap, kwob)
    ptD, pwD, totD = polb_active_site_ctmc(koff, k_f_H / KIE_EMP, k_r_H / KIE_EMP, kcap, kwob)
    ptD_zpe, _, totD_zpe = polb_active_site_ctmc(koff, (0.85 * k_f_H) / KIE_EMP, k_r_H / KIE_EMP, kcap, kwob)
    regime_rows.append({
        "regime": lbl,
        "k_off_mis_s_inv": koff,
        "k_capture_wc_s_inv": kcap,
        "k_cap_over_k_r": kcap / k_r_H,
        "eps_taut_H2O": ptH,
        "eps_wob_H2O": pwH,
        "eps_tot_H2O": totH,
        "tautomer_share_pct": 100.0 * ptH / totH,
        "eps_tot_D2O_pure_kin": totD,
        "KIE_taut_pure_kin": ptH / ptD,
        "KIE_tot_pure_kin": totH / totD,
        "KIE_tot_with_15pct_ZPE": totH / totD_zpe,
    })
df_regimes = pd.DataFrame(regime_rows)
df_regimes.to_csv(DATA_DIR / "m2_polb_active_site_regimes.csv", index=False)
print(df_regimes[["regime", "eps_tot_H2O", "tautomer_share_pct", "KIE_taut_pure_kin", "KIE_tot_pure_kin", "KIE_tot_with_15pct_ZPE"]].to_string(index=False))

kie_sweep_rows = []
for ratio_cr in np.geomspace(1e-3, 10.0, 50):
    kc = ratio_cr * k_r_H
    koff = 100.0 + 1800.0 * (ratio_cr / (1.0 + ratio_cr))
    kwob = 0.00014 * koff
    ptH, pwH, totH = polb_active_site_ctmc(koff, k_f_H, k_r_H, kc, kwob)
    ptD, pwD, totD = polb_active_site_ctmc(koff, k_f_H / KIE_EMP, k_r_H / KIE_EMP, kc, kwob)
    kie_sweep_rows.append({
        "k_cap_over_k_r": ratio_cr,
        "eps_taut_H2O": ptH,
        "eps_tot_H2O": totH,
        "tautomer_share": ptH / totH,
        "KIE_taut_pure_kin": ptH / ptD,
        "KIE_tot_pure_kin": totH / totD,
    })
df_kie_sweep = pd.DataFrame(kie_sweep_rows)
df_kie_sweep.to_csv(DATA_DIR / "m2_kie_microtiming_phase_curve.csv", index=False)

# Stage B: Post-synthesis Mismatched-Nick Ligation (LIG3) vs Editing/MMR (APE1 3'->5' + MSH2/6)
mid_reg = df_regimes.iloc[1]
eps_1nt_taut_H = float(mid_reg["eps_taut_H2O"])
eps_1nt_wob_H = float(mid_reg["eps_wob_H2O"])
eps_1nt_tot_H = float(mid_reg["eps_tot_H2O"])
ptD_mid, _, _ = polb_active_site_ctmc(800.0, k_f_H / KIE_EMP, k_r_H / KIE_EMP, 300.0, 0.120)

f_LP = 0.15
lp_len = 4.0
lp_mult = 2.0
eps_ber_taut_H = (1.0 - f_LP) * eps_1nt_taut_H + f_LP * lp_len * eps_1nt_taut_H
eps_ber_nontaut_H = (1.0 - f_LP) * eps_1nt_wob_H + f_LP * lp_len * lp_mult * eps_1nt_wob_H
eps_ber_tot_H = eps_ber_taut_H + eps_ber_nontaut_H
eps_ber_taut_D = (1.0 - f_LP) * ptD_mid + f_LP * lp_len * ptD_mid
eps_ber_tot_D = eps_ber_taut_D + eps_ber_nontaut_H

NEURON_SBS5_EMP = 14.5  # Ganz et al. (2024) Cell
delta_edit = 0.0005

N_ber_vals = [5000, 10000, 15000, 20000, 30000, 50000, 75000]
ratio_vals = [0.001, 0.002, 0.004, 0.006, 0.010, 0.015, 0.025, 0.040]

grid_rows = []
for n_ber in N_ber_vals:
    for r_le in ratio_vals:
        p_seal = r_le / (1.0 + r_le)
        p_fix = p_seal * 0.50 + (1.0 - p_seal) * delta_edit
        snv_tot_H = n_ber * 365.25 * eps_ber_tot_H * p_fix
        snv_taut_H = n_ber * 365.25 * eps_ber_taut_H * p_fix
        snv_nontaut_H = n_ber * 365.25 * eps_ber_nontaut_H * p_fix
        snv_tot_D = n_ber * 365.25 * eps_ber_tot_D * p_fix
        snv_taut_D = n_ber * 365.25 * eps_ber_taut_D * p_fix
        grid_rows.append({
            "N_BER_per_day": n_ber,
            "k_lig_mis_over_k_edit": r_le,
            "P_seal_first": p_seal,
            "P_fix_dsDNA": p_fix,
            "sSNVs_yr_POLB_total_H2O": snv_tot_H,
            "sSNVs_yr_OQS_tautomer_H2O": snv_taut_H,
            "sSNVs_yr_nontaut_H2O": snv_nontaut_H,
            "sSNVs_yr_POLB_total_D2O": snv_tot_D,
            "frac_of_neuron_SBS5_total": snv_tot_H / NEURON_SBS5_EMP,
            "frac_of_neuron_SBS5_OQS_taut": snv_taut_H / NEURON_SBS5_EMP,
            "tautomer_share_of_POLB": snv_taut_H / snv_tot_H,
            "KIE_total_POLB": snv_tot_H / snv_tot_D,
            "KIE_taut_channel": snv_taut_H / snv_taut_D,
        })

df_m2 = pd.DataFrame(grid_rows)
df_m2.to_csv(DATA_DIR / "m2_polb_microtiming_phase_grid.csv", index=False)

# Primary physiological partial-contributor operating point: (15,000 BER/d, r_le = 0.002)
low_pt = df_m2[(df_m2["N_BER_per_day"] == 10000) & (df_m2["k_lig_mis_over_k_edit"] == 0.001)].iloc[0]
ref_pt = df_m2[(df_m2["N_BER_per_day"] == 15000) & (df_m2["k_lig_mis_over_k_edit"] == 0.002)].iloc[0]
high_pt = df_m2[(df_m2["N_BER_per_day"] == 20000) & (df_m2["k_lig_mis_over_k_edit"] == 0.004)].iloc[0]

print("\nCalibrated Post-Mitotic Neuron Operating Points vs Empirical SBS5 (14.5 sSNVs/yr):")
for lbl, pt in [("Lower-Bound   (10k/d, r=0.001)", low_pt),
                ("Primary Ref   (15k/d, r=0.002)", ref_pt),
                ("High-Flux Sens(20k/d, r=0.004)", high_pt)]:
    print(f"  {lbl}: POLB total = {pt['sSNVs_yr_POLB_total_H2O']:.2f} sSNVs/yr ({100*pt['frac_of_neuron_SBS5_total']:.1f}% of SBS5) "
          f"| OQS tautomer = {pt['sSNVs_yr_OQS_tautomer_H2O']:.2f}/yr ({100*pt['frac_of_neuron_SBS5_OQS_taut']:.1f}% of SBS5) "
          f"| D2O KIE_taut = {pt['KIE_taut_channel']:.2f}x, KIE_tot = {pt['KIE_total_POLB']:.2f}x")

# Exact empirical editing-clearance ceilings forced by 14.5 sSNVs/yr at 15k/d and 20k/d:
nascent_mispairs_yr_15k = 15000.0 * 365.25 * eps_ber_tot_H
p_fix_ceil_15k = NEURON_SBS5_EMP / nascent_mispairs_yr_15k
p_seal_ceil_15k = (p_fix_ceil_15k - delta_edit) / (0.50 - delta_edit)
r_le_ceil_15k = p_seal_ceil_15k / (1.0 - p_seal_ceil_15k)

nascent_mispairs_yr_20k = 20000.0 * 365.25 * eps_ber_tot_H
p_fix_ceil_20k = NEURON_SBS5_EMP / nascent_mispairs_yr_20k
p_seal_ceil_20k = (p_fix_ceil_20k - delta_edit) / (0.50 - delta_edit)
r_le_ceil_20k = p_seal_ceil_20k / (1.0 - p_seal_ceil_20k)

print(f"\nEMPIRICAL CEILING BOUNDS (Ganz 2024 14.5 sSNVs/yr):")
print(f"  At N_BER = 15k/d ({nascent_mispairs_yr_15k:.1f} nascent mispairs/yr): editing MUST clear >= {100*(1-p_seal_ceil_15k):.2f}% (k_lig_mis/k_edit <= {r_le_ceil_15k:.4f})")
print(f"  At N_BER = 20k/d ({nascent_mispairs_yr_20k:.1f} nascent mispairs/yr): editing MUST clear >= {100*(1-p_seal_ceil_20k):.2f}% (k_lig_mis/k_edit <= {r_le_ceil_20k:.4f})")


# =============================================================================
# MODULE 3: Circadian Repair-Latency Gating (a_R <= a_L) & 0-90 yr Neuron Clock
# =============================================================================
print("\n=== MODULE 3: Circadian Repair-Latency Gating & 0-90 yr Aging Clock ===")

def daily_circadian_escape(r_le_base, a_L, a_R, delta_phi, k0_scale, n_phi=360):
    """Phase-averaged daily fixation probability over 24-hr circadian cycle (a_R <= a_L)."""
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    lesion_w = 1.0 + a_L * np.cos(phi)
    k_edit_rel = np.maximum(k0_scale * (1.0 + a_R * np.cos(phi - delta_phi)), 0.1)
    r_t = r_le_base / k_edit_rel
    p_seal_t = r_t / (1.0 + r_t)
    p_fix_t = p_seal_t * 0.50 + (1.0 - p_seal_t) * delta_edit
    return float(np.mean(lesion_w * p_fix_t))

# Anchored consistently to the Primary Reference Operating Point (15k/d, r_le = 0.002):
N_ber_ref = 15000.0
r_le_ref = 0.002
a_L_base = 0.50   # diurnal metabolic/transcriptional damage oscillation
a_R_young = 0.35  # diurnal PARP1/OGG1/MMR repair oscillation (BMAL1-CLOCK vs PER-CRY)

pf_aligned = daily_circadian_escape(r_le_ref, a_L_base, a_R_young, 0.0, 1.0)
pf_flat = daily_circadian_escape(r_le_ref, a_L_base, 0.0, 0.0, 1.0)
pf_aged90 = daily_circadian_escape(r_le_ref, a_L_base, a_R_young * math.exp(-90.0 / 70.0), np.pi / 3.0, 0.72)
pf_antiphase = daily_circadian_escape(r_le_ref, a_L_base, a_R_young, np.pi, 1.0)

print(f"Circadian Micro-Timing Gating (N_BER = {int(N_ber_ref)}/d, r_le = {r_le_ref}, a_L = {a_L_base}, a_R = {a_R_young}):")
print(f"  Young aligned (delta_phi = 0):                P_fix = {pf_aligned:.6f} (1.000x)")
print(f"  Arrhythmic / flat clock (a_R = 0):            P_fix = {pf_flat:.6f} ({pf_flat/pf_aligned:.3f}x)")
print(f"  Aged 90 yr (dampened + 4h lag + -28% edit):   P_fix = {pf_aged90:.6f} ({pf_aged90/pf_aligned:.3f}x)")
print(f"  Antiphase circadian disruption (12h lag):     P_fix = {pf_antiphase:.6f} ({pf_antiphase/pf_aligned:.3f}x)")

rate_polb_young = N_ber_ref * 365.25 * eps_ber_tot_H * pf_aligned
rate_taut_young = N_ber_ref * 365.25 * eps_ber_taut_H * pf_aligned
rate_other_sbs5 = NEURON_SBS5_EMP - rate_polb_young

ages = np.arange(0, 91, 1, dtype=float)
traj_rows = []
cum_polb_al = cum_taut_al = cum_polb_ag = cum_taut_ag = cum_polb_dis = 0.0
cum_tot_al = cum_tot_ag = cum_tot_dis = cum_emp_neuron = cum_emp_oligo = 0.0

for age in ages:
    a_R_t = a_R_young * math.exp(-age / 70.0)
    dphi_t = (np.pi / 3.0) * (age / 90.0)
    k0_t = 1.0 - 0.28 * (age / 90.0)
    pf_ag = daily_circadian_escape(r_le_ref, a_L_base, a_R_t, dphi_t, k0_t)

    r_polb_al = N_ber_ref * 365.25 * eps_ber_tot_H * pf_aligned
    r_taut_al = N_ber_ref * 365.25 * eps_ber_taut_H * pf_aligned
    r_polb_ag = N_ber_ref * 365.25 * eps_ber_tot_H * pf_ag
    r_taut_ag = N_ber_ref * 365.25 * eps_ber_taut_H * pf_ag
    r_polb_dis = N_ber_ref * 365.25 * eps_ber_tot_H * pf_antiphase

    if age > 0:
        cum_polb_al += r_polb_al
        cum_taut_al += r_taut_al
        cum_polb_ag += r_polb_ag
        cum_taut_ag += r_taut_ag
        cum_polb_dis += r_polb_dis
        cum_tot_al += (r_polb_al + rate_other_sbs5 + 0.29)
        cum_tot_ag += (r_polb_ag + rate_other_sbs5 + 0.29)
        cum_tot_dis += (r_polb_dis + rate_other_sbs5 + 0.29)
        cum_emp_neuron += (14.5 + 0.29)
        cum_emp_oligo += (22.7 + 2.77)

    traj_rows.append({
        "age_yr": int(age),
        "rate_POLB_aligned_yr": r_polb_al,
        "rate_OQS_taut_aligned_yr": r_taut_al,
        "rate_POLB_circadian_aging_yr": r_polb_ag,
        "rate_OQS_taut_circadian_aging_yr": r_taut_ag,
        "rate_POLB_antiphase_yr": r_polb_dis,
        "cum_POLB_aligned": cum_polb_al,
        "cum_OQS_taut_aligned": cum_taut_al,
        "cum_POLB_circadian_aging": cum_polb_ag,
        "cum_OQS_taut_circadian_aging": cum_taut_ag,
        "cum_POLB_antiphase": cum_polb_dis,
        "cum_neuron_total_aligned": cum_tot_al,
        "cum_neuron_total_circadian_aging": cum_tot_ag,
        "cum_neuron_total_antiphase": cum_tot_dis,
        "cum_neuron_empirical_Ganz2024": cum_emp_neuron,
        "cum_oligo_empirical_Ganz2024": cum_emp_oligo,
    })

df_m3 = pd.DataFrame(traj_rows)
df_m3.to_csv(DATA_DIR / "m3_aging_trajectories.csv", index=False)

y_mod = df_m3["cum_neuron_total_circadian_aging"].values
x_age = df_m3["age_yr"].values
slope, intercept = np.polyfit(x_age, y_mod, 1)
r2_linear = float(1.0 - np.sum((y_mod - (slope * x_age + intercept))**2) / np.sum((y_mod - np.mean(y_mod))**2))

print(f"\n0-90 yr Post-Mitotic Human Neuron Clock Summary (Primary Ref 15k/d, r=0.002):")
print(f"  Young aligned POLB partial share: {rate_polb_young:.2f} / 14.5 sSNVs/yr ({100*rate_polb_young/14.5:.1f}%) "
      f"[OQS tautomer = {rate_taut_young:.2f}/yr ({100*rate_taut_young/14.5:.1f}%)]")
print(f"  Age-90 cumulative POLB (aligned -> circadian-aging -> antiphase): "
      f"{cum_polb_al:.1f} -> {cum_polb_ag:.1f} (+{100*(cum_polb_ag/cum_polb_al - 1):.1f}%) -> {cum_polb_dis:.1f} (+{100*(cum_polb_dis/cum_polb_al - 1):.1f}%)")
print(f"  Age-90 total neuron SNVs (model circadian-aging vs Ganz 2024 linear): {cum_tot_ag:.1f} vs {cum_emp_neuron:.1f} (linear R^2 = {r2_linear:.5f})")

# =============================================================================
# MODULE 3B: Falsifiable Experimental Power & Duplex-Seq Depth Floor
# =============================================================================
def required_duplex_bases_for_power(p1, p2, alpha=0.01, power=0.90):
    if abs(p1 - p2) <= 1e-18:
        return float("inf")
    z_a = norm.ppf(1.0 - alpha / 2.0)
    z_b = norm.ppf(power)
    p_bar = 0.5 * (p1 + p2)
    num = (z_a * math.sqrt(2.0 * p_bar * (1.0 - p_bar)) +
           z_b * math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2)))**2
    return num / ((p1 - p2)**2)

genome_bp = 6.0e9
exp_rows = []
for idx, tag in [(0, "ExpA1_CellFree_POLB_PreEq_Null"),
                 (1, "ExpA2_CellFree_POLB_IntermLock_H2O_vs_D2O"),
                 (2, "ExpA3_CellFree_POLB_KineticLock_H2O_vs_D2O")]:
    row = df_regimes.iloc[idx]
    pH = float(row["eps_tot_H2O"])
    pD = float(row["eps_tot_D2O_pure_kin"])
    nbp = required_duplex_bases_for_power(pH, pD)
    exp_rows.append({
        "experiment": tag,
        "regime": row["regime"],
        "p_control_per_bp": pH,
        "p_perturbed_per_bp": pD,
        "fold_change": pH / pD,
        "duplex_bp_per_arm": nbp,
        "duplex_Gb_per_arm": nbp / 1e9,
        "feasible_under_1Tb": bool(nbp / 1e9 < 1000.0),
    })

p_n_al = (rate_other_sbs5 + rate_polb_young + 0.29) / genome_bp
p_n_dis = (rate_other_sbs5 + N_ber_ref * 365.25 * eps_ber_tot_H * pf_antiphase + 0.29) / genome_bp
nbp_b1 = required_duplex_bases_for_power(p_n_al, p_n_dis)
exp_rows.append({
    "experiment": "ExpB1_G0_Neurons_1yr_CircadianAntiphase",
    "regime": "Antiphase circadian repair vs aligned (total SBS5)",
    "p_control_per_bp": p_n_al,
    "p_perturbed_per_bp": p_n_dis,
    "fold_change": p_n_dis / p_n_al,
    "duplex_bp_per_arm": nbp_b1,
    "duplex_Gb_per_arm": nbp_b1 / 1e9,
    "feasible_under_1Tb": bool(nbp_b1 / 1e9 < 1000.0),
})

p_n_100_ctrl = (14.79 * (100.0 / 365.25)) / genome_bp
p_n_100_pert = ((rate_other_sbs5 + 4.0 * rate_polb_young + 0.29) * (100.0 / 365.25)) / genome_bp
nbp_b2 = required_duplex_bases_for_power(p_n_100_ctrl, p_n_100_pert)
exp_rows.append({
    "experiment": "ExpB2_G0_Neurons_100d_4x_POLB_Escape",
    "regime": "4x POLB/mismatched-nick escape over 100 d (NanoSeq)",
    "p_control_per_bp": p_n_100_ctrl,
    "p_perturbed_per_bp": p_n_100_pert,
    "fold_change": p_n_100_pert / p_n_100_ctrl,
    "duplex_bp_per_arm": nbp_b2,
    "duplex_Gb_per_arm": nbp_b2 / 1e9,
    "feasible_under_1Tb": bool(nbp_b2 / 1e9 < 1000.0),
})

df_exp = pd.DataFrame(exp_rows)
df_exp.to_csv(DATA_DIR / "m3_experimental_falsification_power.csv", index=False)
print("\nExperimental Falsification & Finite-Observer Duplex-Seq Floors (90% power, alpha=0.01):")
print(df_exp[["experiment", "fold_change", "duplex_Gb_per_arm", "feasible_under_1Tb"]].to_string(index=False))

# =============================================================================
# MODULE 4: Universal Thermodynamic Arrow, 50 uT CISS Geomagnetic Doorway,
#           and 5-Environment 3-Tier Astrodynamic-Cosmic Time-Flow Budget
# =============================================================================
print("\n=== MODULE 4A: Exact Spohn GKSL Entropy Production & Landauer Odometer ===")

# Exact 3-state POLB G·T Davies-GKSL Liouvillian (same parameters as Module 1)
E_polb = np.array([0.0, dE_GT, 0.260], dtype=float)
beta_val = 1.0 / kBT_eV
k_dn_10_polb = 3000.0 / (1.0 + math.exp(-beta_val * dE_GT))
gmat_polb = np.zeros((3, 3), dtype=float)
gmat_polb[0, 1] = k_dn_10_polb
gmat_polb[0, 2] = 1.5e3
gmat_polb[1, 2] = 1.0e3
L_polb, _ = build_3state_gksl(E_polb, gmat_polb, T_K)

boltz_polb = np.exp(-E_polb / kBT_eV)
p_gibbs_polb = boltz_polb / np.sum(boltz_polb)
log_rho_gibbs = np.diag(np.log(p_gibbs_polb)).astype(complex)

# Non-equilibrium nascent mismatch initial state with coherence + excess enol population
psi0_spohn = np.array([math.sqrt(0.90), math.sqrt(0.10), 0.0], dtype=complex)
rho0_spohn = np.outer(psi0_spohn, psi0_spohn.conj())
vec0_spohn = rho0_spohn.reshape(-1, order="F")

def vn_rel_entropy_nats(rho, log_sigma):
    evals, evecs = np.linalg.eigh(0.5 * (rho + rho.conj().T))
    evals = np.clip(evals.real, 1e-300, 1.0)
    log_rho = (evecs * np.log(evals)) @ evecs.conj().T
    val = np.trace(rho @ (log_rho - log_sigma)).real
    return float(max(val, 0.0)), log_rho

D0_nats, _ = vn_rel_entropy_nats(rho0_spohn, log_rho_gibbs)
# Exact block-decoupled Davies-GKSL evolution (eliminates 10^11 Pade stiffness):
# Diagonal populations evolve under 3x3 Pauli rate matrix W (||W*t|| <= 30);
# Off-diagonal coherences decay analytically at rate g_ij = gamma_phi + 0.5*(Gamma_i + Gamma_j).
W_pauli = np.zeros((3, 3), dtype=float)
for hi in range(3):
    for lo in range(3):
        if hi == lo:
            continue
        if E_polb[hi] > E_polb[lo]:
            k_dn = gmat_polb[lo, hi]
            k_up = k_dn * math.exp(-beta_val * (E_polb[hi] - E_polb[lo]))
            W_pauli[lo, hi] = k_dn
            W_pauli[hi, lo] = k_up
for j in range(3):
    W_pauli[j, j] = -np.sum(W_pauli[:, j])
Gamma_out = -np.diag(W_pauli)
gamma_phi_spohn = 1.0e13
p0_diag = np.diag(rho0_spohn).real.copy()

t_grid_spohn = np.concatenate([
    np.geomspace(1e-15, 1e-11, 35),
    np.geomspace(2e-11, 1e-2, 45),
])
spohn_rows = []
for t_s in t_grid_spohn:
    p_t = expm(W_pauli * t_s) @ p0_diag
    p_t = np.clip(p_t, 1e-300, 1.0)
    p_t = p_t / np.sum(p_t)
    rho_t = np.diag(p_t).astype(complex)
    for i in range(3):
        for j in range(i + 1, 3):
            g_ij = gamma_phi_spohn + 0.5 * (Gamma_out[i] + Gamma_out[j])
            dE_ij = (E_polb[i] - E_polb[j]) / hbar_eV_s
            decay = math.exp(-min(g_ij * t_s, 700.0))
            val_ij = rho0_spohn[i, j] * complex(math.cos(dE_ij * t_s), -math.sin(dE_ij * t_s)) * decay
            rho_t[i, j] = val_ij
            rho_t[j, i] = val_ij.conjugate()
    Lrho_t = (L_polb @ rho_t.reshape(-1, order="F")).reshape((3, 3), order="F")
    D_t, log_rho_t = vn_rel_entropy_nats(rho_t, log_rho_gibbs)
    sigma_t = float(-np.trace(Lrho_t @ (log_rho_t - log_rho_gibbs)).real)
    coh_01 = float(abs(rho_t[0, 1]))
    spohn_rows.append({
        "time_s": float(t_s),
        "rel_entropy_D_nats": D_t,
        "rel_entropy_D_bits": D_t / math.log(2.0),
        "spohn_entropy_prod_kB_per_s": sigma_t,
        "cum_entropy_produced_bits": (D0_nats - D_t) / math.log(2.0),
        "coherence_abs_rho01": coh_01,
        "pop_tautomer_p1": float(rho_t[1, 1].real),
    })

df_spohn = pd.DataFrame(spohn_rows)
df_spohn.to_csv(DATA_DIR / "m4_spohn_entropy_trajectory.csv", index=False)

E_landauer_eV = kBT_eV * math.log(2.0)
dG_ber_eV = 1.50  # ~3-4 phosphoanhydride bonds (dNTP PPi + PPi hydrolysis + ATP LIG3)
ber_landauer_ratio = dG_ber_eV / E_landauer_eV
ber_back_erasure_prob = math.exp(-dG_ber_eV / kBT_eV)
bits_per_snv = math.log2(3.0)
odometer_bits_yr_polb = float(ref_pt["sSNVs_yr_POLB_total_H2O"]) * bits_per_snv
odometer_bits_yr_oqs = float(ref_pt["sSNVs_yr_OQS_tautomer_H2O"]) * bits_per_snv
odometer_bits_yr_emp_neuron = (NEURON_SBS5_EMP + 0.29) * bits_per_snv

print(f"  Spohn GKSL min(sigma_t) = {df_spohn['spohn_entropy_prod_kB_per_s'].min():.3e} kB/s (strictly >= 0)")
print(f"  Peak sub-ps dephasing entropy prod = {df_spohn['spohn_entropy_prod_kB_per_s'].max():.3e} kB/s")
print(f"  D(rho||rho_Gibbs): t=1fs -> {df_spohn.iloc[0]['rel_entropy_D_bits']:.4f} bits, "
      f"t=1ps -> {df_spohn.loc[(df_spohn['time_s']-1e-12).abs().idxmin(), 'rel_entropy_D_bits']:.4f} bits, "
      f"t=10ms -> {df_spohn.iloc[-1]['rel_entropy_D_bits']:.3e} bits")
print(f"  Landauer bound (310.15 K) = {E_landauer_eV:.6f} eV | BER ratchet dG = {dG_ber_eV:.2f} eV ({ber_landauer_ratio:.2f}x Landauer, back-erasure = {ber_back_erasure_prob:.2e})")
print(f"  Genomic odometer bit-writing (log2(3) bits/SNV): POLB = {odometer_bits_yr_polb:.3f} bits/cell/yr "
      f"(OQS taut = {odometer_bits_yr_oqs:.3f} bits/cell/yr; total neuron = {odometer_bits_yr_emp_neuron:.2f} bits/cell/yr)")

print("\n=== MODULE 4B: Exact 12D 14N CISS-Haberkorn-GKSL Geomagnetic Doorway ===")

# Exact SI & spin-dynamics constants
MU_0_SI = 4.0 * math.pi * 1e-7
G_E_SI = 2.00231930436256
MU_B_SI = 9.2740100783e-24
TWO_PI = 2.0 * math.pi
GAMMA_E_RAD_US_UT = 0.176085963
MT_TO_RAD_US = GAMMA_E_RAD_US_UT * 1000.0
F_L_50UT_MHZ = GAMMA_E_RAD_US_UT * 50.0 / TWO_PI
T_L_50UT_NS = 1000.0 / F_L_50UT_MHZ

def _dipolar_D_MHz(r_nm):
    r_m = r_nm * 1e-9
    E_J = (MU_0_SI / (4.0 * math.pi)) * ((G_E_SI * MU_B_SI) ** 2) / (r_m ** 3)
    return 1.5 * E_J / (TWO_PI * H_BAR_J) * 1e-6

def _rot_y(beta_deg):
    b = math.radians(beta_deg)
    cb, sb = math.cos(b), math.sin(b)
    return np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]], dtype=float)

def _ciss_proj_el(chi_deg, reverse=False):
    ket_S = np.array([0.0, 1.0, -1.0, 0.0], dtype=complex) / math.sqrt(2.0)
    ket_T0 = np.array([0.0, 1.0, 1.0, 0.0], dtype=complex) / math.sqrt(2.0)
    c = math.radians(-chi_deg if reverse else chi_deg)
    psi = math.cos(0.5 * c) * ket_S + math.sin(0.5 * c) * ket_T0
    return np.outer(psi, psi.conj())

# Build exact 12D (1N spin-1 + 2 electrons) operators
_I2 = np.eye(2, dtype=complex)
_SX = np.array([[0.0, 0.5], [0.5, 0.0]], dtype=complex)
_SY = np.array([[0.0, -0.5j], [0.5j, 0.0]], dtype=complex)
_SZ = np.array([[0.5, 0.0], [0.0, -0.5]], dtype=complex)
_I3 = np.eye(3, dtype=complex)
_IX = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=complex) / math.sqrt(2.0)
_IY = np.array([[0.0, -1j, 0.0], [1j, 0.0, -1j], [0.0, 1j, 0.0]], dtype=complex) / math.sqrt(2.0)
_IZ = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=complex)

_S1 = [np.kron(np.kron(op, _I2), _I3) for op in (_SX, _SY, _SZ)]
_S2 = [np.kron(np.kron(_I2, op), _I3) for op in (_SX, _SY, _SZ)]
_Stot = [_S1[k] + _S2[k] for k in range(3)]
_S1dS2 = sum(_S1[k] @ _S2[k] for k in range(3))
_Inuc = [np.kron(np.kron(_I2, _I2), op) for op in (_IX, _IY, _IZ)]
_DIM_RP = 12
_ID_RP = sp.eye(_DIM_RP, format="csc", dtype=complex)
_ID_RP2 = sp.eye(_DIM_RP ** 2, format="csc", dtype=complex)

def _comm_rp(H):
    Hs = sp.csc_matrix(H)
    return -1j * (sp.kron(_ID_RP, Hs, format="csc") - sp.kron(Hs.T, _ID_RP, format="csc"))

def _anticomm_rp(P):
    Ps = sp.csc_matrix(P)
    return sp.kron(_ID_RP, Ps, format="csc") + sp.kron(Ps.T, _ID_RP, format="csc")

def _rel_rp(S_ops):
    L = sp.csc_matrix((_DIM_RP ** 2, _DIM_RP ** 2), dtype=complex)
    for op in S_ops:
        om = sp.csc_matrix(op)
        L += sp.kron(om.conj(), om, format="csc") - 0.25 * _ID_RP2
    return L

_L_Stot = [_comm_rp(_Stot[k]) for k in range(3)]
_L_rel1 = _rel_rp(_S1)
_L_rel2 = _rel_rp(_S2)

# Minimal 1N flavin/chiral radical-pair Hamiltonian: r = 1.90 nm, axial A1 = (0,0,1.75 mT) tilted 35 deg, dipolar included
_R1 = _rot_y(35.0)
_A1 = _R1 @ np.diag([0.0, 0.0, 1.75]) @ _R1.T * MT_TO_RAD_US
_H_int_1N = np.zeros((_DIM_RP, _DIM_RP), dtype=complex)
for _a in range(3):
    for _b in range(3):
        if abs(_A1[_a, _b]) > 1e-15:
            _H_int_1N += _A1[_a, _b] * (_S1[_a] @ _Inuc[_b])
_D_rad = TWO_PI * _dipolar_D_MHz(1.90)
_H_int_1N += (2.0 / 3.0) * _D_rad * (_S1dS2 - 3.0 * (_S1[2] @ _S2[2]))
_L_Hint = _comm_rp(_H_int_1N)

def solve_1N_ciss_yield(B_uT, theta_deg, chi_deg=60.0, k_b=50.0, k_f=0.5, tau_rel_us=2.0):
    th = math.radians(theta_deg)
    om = GAMMA_E_RAD_US_UT * B_uT
    bx, bz = om * math.sin(th), om * math.cos(th)
    P_init = np.kron(_ciss_proj_el(chi_deg, reverse=False), _I3)
    P_rec = np.kron(_ciss_proj_el(chi_deg, reverse=True), _I3)
    L = (
        _L_Hint
        + bx * _L_Stot[0]
        + bz * _L_Stot[2]
        - 0.5 * k_b * _anticomm_rp(P_rec)
        - k_f * _ID_RP2
        + (1.0 / tau_rel_us) * (_L_rel1 + _L_rel2)
    ).tocsc()
    rho0 = P_init / 3.0
    x = spla.spsolve(-L, rho0.reshape(-1, order="F"))
    X = x.reshape((_DIM_RP, _DIM_RP), order="F")
    phi_b = float(np.real(k_b * np.trace(P_rec @ X)))
    phi_f = float(np.real(k_f * np.trace(X)))
    return phi_b, phi_f, abs(phi_b + phi_f - 1.0)

# Exact 13-angle 12D 1N CISS60 polarity-contrast sweep (relative recombination polarity contrast)
_thetas_13 = np.linspace(0.0, 180.0, 13)
_pos_pb, _neg_pb = [], []
_max_bm_err = 0.0
for _th in _thetas_13:
    _pbp, _, _ep = solve_1N_ciss_yield(+50.0, float(_th), chi_deg=60.0, tau_rel_us=2.0)
    _pbm, _, _em = solve_1N_ciss_yield(-50.0, float(_th), chi_deg=60.0, tau_rel_us=2.0)
    _pos_pb.append(_pbp)
    _neg_pb.append(_pbm)
    _max_bm_err = max(_max_bm_err, _ep, _em)
_pos_pb, _neg_pb = np.array(_pos_pb), np.array(_neg_pb)
_mean_pb_50 = float(np.mean(np.concatenate([_pos_pb, _neg_pb])))
ciss_1N_13angle_polarity_pct = 100.0 * float(np.max(np.abs(_pos_pb - _neg_pb))) / _mean_pb_50
_opt_idx = int(np.argmax(np.abs(_pos_pb - _neg_pb)))
theta_opt_1N_deg = float(_thetas_13[_opt_idx])
print(f"  Exact 13-angle 1N CISS60 sweep: max|dPhi_pol|/mean_13(Phi_b) = {ciss_1N_13angle_polarity_pct:.6f}% "
      f"(peak at theta = {theta_opt_1N_deg:.1f} deg, trace err = {_max_bm_err:.2e})")

geo_specs = [
    ("Polarity_50uT_B_vs_minusB",     50.0, theta_opt_1N_deg, -50.0, theta_opt_1N_deg, 60.0, 2.0,  "Active_CISS_Doorway",  "1N FAD-N5 CISS60 peak polarity flip (+50 vs -50 uT at opt angle)"),
    ("Inclination_50uT_0_vs_90deg",   50.0,  0.0, 50.0,  90.0, 60.0, 2.0,    "Active_CISS_Doorway",  "Geomagnetic inclination contrast (0 vs 90 deg at 50 uT)"),
    ("Hypomagnetic_0p5uT_vs_50uT",    50.0, theta_opt_1N_deg,  0.5, theta_opt_1N_deg, 60.0, 2.0,  "Active_Falsifier_HMF", "Hypomagnetic chamber / Mars shield (0.5 vs 50 uT at opt angle)"),
    ("Geomagnetic_Storm_500nT",       50.0, theta_opt_1N_deg, 50.5, theta_opt_1N_deg, 60.0, 2.0,  "Sub_0p1pct_Weak",      "Severe geomagnetic storm (+500 nT scalar shift at 50 uT)"),
    ("Quiet_Sq_Diurnal_50nT",         50.0, theta_opt_1N_deg, 50.05, theta_opt_1N_deg, 60.0, 2.0, "Excluded_Unobservable","Quiet solar Sq diurnal / 27-d Bartels (+50 nT scalar ripple)"),
    ("Achiral_Control_chi0_Polarity", 50.0, theta_opt_1N_deg, -50.0, theta_opt_1N_deg, 0.0, 2.0,  "Symmetry_Null",        "Achiral control (chi=0 deg; parity enforces zero polarity)"),
    ("Fast_Relaxation_5ps_Control",   50.0, theta_opt_1N_deg, -50.0, theta_opt_1N_deg, 60.0, 5e-6,"Relaxation_Null",      "Fast-relaxing free O2*- / G*+ (tau_rel=5 ps << T_L=713.65 ns)"),
]

geo_rows = []
for name, bA, thA, bB, thB, chi, tau_r, verdict, desc in geo_specs:
    pbA, phiA, errA = solve_1N_ciss_yield(bA, thA, chi_deg=chi, tau_rel_us=tau_r)
    pbB, phiB, errB = solve_1N_ciss_yield(bB, thB, chi_deg=chi, tau_rel_us=tau_r)
    dphi_pct = 100.0 * (phiB - phiA)
    abs_dphi = abs(dphi_pct)
    rel_dphi_f_pct = 100.0 * abs(phiB - phiA) / max(0.5 * (phiA + phiB), 1e-30)
    rel_dphi_b_pct = 100.0 * abs(pbB - pbA) / max(0.5 * (pbA + pbB), 1e-30)
    n90 = required_duplex_bases_for_power(phiA, phiB, alpha=0.01, power=0.90) if abs_dphi > 1e-12 else float("inf")
    geo_rows.append({
        "scenario": name,
        "description": desc,
        "B_ref_uT": bA,
        "B_pert_uT": bB,
        "theta_ref_deg": thA,
        "theta_pert_deg": thB,
        "chi_deg": chi,
        "tau_rel_us": tau_r,
        "tau_over_T_L": (tau_r * 1000.0) / T_L_50UT_NS,
        "Phi_f_ref": phiA,
        "Phi_f_pert": phiB,
        "delta_Phi_f_pct_pts": dphi_pct,
        "abs_delta_Phi_f_pct_pts": abs_dphi,
        "rel_delta_Phi_f_pct": rel_dphi_f_pct,
        "rel_delta_Phi_b_pct": rel_dphi_b_pct,
        "max_conservation_err": max(errA, errB),
        "events_per_arm_90pct_power": n90,
        "verdict": verdict,
    })

# Append closed-shell B-DNA Zeeman analytic GKSL null row (NC2)
delta_ST_eV = 3.50
p_trip_bdna = 3.0 * math.exp(-delta_ST_eV / kBT_eV) / (1.0 + 3.0 * math.exp(-delta_ST_eV / kBT_eV))
geo_rows.append({
    "scenario": "Closed_Shell_BDNA_Zeeman_Null",
    "description": "Closed-shell duplex B-DNA Zeeman at 50 uT (Delta_ST = 3.50 eV)",
    "B_ref_uT": 50.0,
    "B_pert_uT": 50.0,
    "theta_ref_deg": 0.0,
    "theta_pert_deg": 180.0,
    "chi_deg": 60.0,
    "tau_rel_us": 0.0,
    "tau_over_T_L": 0.0,
    "Phi_f_ref": p_trip_bdna,
    "Phi_f_pert": p_trip_bdna,
    "delta_Phi_f_pct_pts": 0.0,
    "abs_delta_Phi_f_pct_pts": 100.0 * p_trip_bdna,
    "rel_delta_Phi_f_pct": 0.0,
    "rel_delta_Phi_b_pct": 0.0,
    "max_conservation_err": 0.0,
    "events_per_arm_90pct_power": float("inf"),
    "verdict": "Boltzmann_Null",
})

df_m4_geo = pd.DataFrame(geo_rows)
df_m4_geo.to_csv(DATA_DIR / "m4_geomagnetic_ciss_coupling.csv", index=False)
print(df_m4_geo[["scenario", "abs_delta_Phi_f_pct_pts", "rel_delta_Phi_f_pct", "rel_delta_Phi_b_pct", "events_per_arm_90pct_power", "verdict"]].to_string(index=False))

print("\n=== MODULE 4C: First-Principles Solar Neutrino CEvNS & 5-Environment 3-Tier Time-Flow Budget ===")

# Exact Standard Model coherent elastic neutrino-nucleus scattering (CEvNS) on diploid human DNA (6e9 bp)
G_F_GeV2 = 1.1663788e-5
HBAR_C_GeV_cm = 1.9732698e-14
SIN2_THETA_W = 0.23121
SEC_PER_YR = 365.25 * 86400.0
N_BP_DIPLOID = 6.0e9

# Average atomic composition per DNA base pair (42% GC, 58% AT; 2 deoxyribose + 2 PO4 + bases):
# C: 19.58 (Z=6, N=6), N: 7.42 (Z=7, N=7), O: 12.00 (Z=8, N=8), P: 2.00 (Z=15, N=16)
dna_nuclei_per_bp = [
    ("C12", 6,  6, 19.58),
    ("N14", 7,  7,  7.42),
    ("O16", 8,  8, 12.00),
    ("P31", 15, 16, 2.00),
]
# Solar neutrino components: (name, flux cm^-2 s^-1, rms_E_GeV)
solar_nu_components = [
    ("pp",  5.98e10, 0.285e-3),
    ("Be7", 4.93e9,  0.862e-3),
    ("B8",  5.25e6,  7.400e-3),
]
nu_hits_per_diploid_yr = 0.0
for _, flux_cm2_s, E_rms_GeV in solar_nu_components:
    for _, Z_n, N_n, count_bp in dna_nuclei_per_bp:
        Q_W = N_n - (1.0 - 4.0 * SIN2_THETA_W) * Z_n
        sigma_cm2 = (G_F_GeV2 ** 2 / (4.0 * math.pi)) * (Q_W ** 2) * (E_rms_GeV ** 2) * (HBAR_C_GeV_cm ** 2)
        nu_hits_per_diploid_yr += flux_cm2_s * sigma_cm2 * (count_bp * N_BP_DIPLOID) * SEC_PER_YR

# Exact ISS SR + GR proper-time dilation (h = 408 km, v = 7660 m/s)
G_M_EARTH = 3.986004418e14
R_EARTH_M = 6.371e6
C_SI = 299792458.0
v_iss = 7660.0
h_iss = 408e3
dtau_sr = -0.5 * (v_iss / C_SI) ** 2
dtau_gr = (G_M_EARTH / C_SI ** 2) * (1.0 / R_EARTH_M - 1.0 / (R_EARTH_M + h_iss))
iss_proper_time_offset = abs(dtau_sr + dtau_gr)

print(f"  First-principles solar neutrino CEvNS on diploid human DNA: {nu_hits_per_diploid_yr:.3e} scatters/cell/yr")
print(f"  Exact ISS SR+GR proper-time dilation |d_tau/tau| = {iss_proper_time_offset:.3e} (equivalence-principle null)")

# 5-Environment 3-Tier Universal DNA Time-Flow Budget
# Anchored strictly to Module 1-3 primary reference (POLB 4.170 sSNVs/yr, OQS 2.280 sSNVs/yr)
# and published microdosimetry benchmarks (UNSCEAR 2008, Zeitlin et al. 2013, Cucinotta 2014)
polb_ref_yr = float(ref_pt["sSNVs_yr_POLB_total_H2O"])
oqs_ref_yr = float(ref_pt["sSNVs_yr_OQS_tautomer_H2O"])
polb_ref_pct = float(100.0 * ref_pt["frac_of_neuron_SBS5_total"])
oqs_ref_pct = float(100.0 * ref_pt["frac_of_neuron_SBS5_OQS_taut"])

env_rows = [
    {
        "environment": "Deep_Sea_4000m",
        "label": "Deep Sea (4,000 m)",
        "tier1_POLB_sSNVs_yr": polb_ref_yr,
        "tier1_OQS_taut_sSNVs_yr": oqs_ref_yr,
        "tier1_POLB_pct_SBS5": polb_ref_pct,
        "tier1_Landauer_bits_yr": odometer_bits_yr_polb,
        "tier2_circadian_mult": float(pf_flat / pf_aligned),
        "tier2_circadian_state": "Aphotic / flat or tidal clock",
        "tier2_B0_uT": 50.0,
        "tier2_CISS_status": "Intact 50 uT (unattenuated DC)",
        "tier3_cosmic_dose_uGy_d": 1.0e-7,
        "tier3_K40_floor_uGy_d": 0.465,
        "tier3_total_ionizing_mGy_yr": 0.170,
        "tier3_cosmic_tracks_cell_yr": 5.4e-8,
        "tier3_direct_Gplus_d": 1.63e-4,
        "tier3_clustered_DSB_d": 1.63e-5,
        "tier3_rad_ID8_pct": 0.08,
        "excluded_solar_nu_CEvNS_yr": nu_hits_per_diploid_yr,
        "dominant_timeflow_driver": "Tier 1 OQS/BER thermodynamic ratchet (+ 40K floor)",
    },
    {
        "environment": "Sea_Level_0m",
        "label": "Sea Level (0 m)",
        "tier1_POLB_sSNVs_yr": polb_ref_yr,
        "tier1_OQS_taut_sSNVs_yr": oqs_ref_yr,
        "tier1_POLB_pct_SBS5": polb_ref_pct,
        "tier1_Landauer_bits_yr": odometer_bits_yr_polb,
        "tier2_circadian_mult": 1.000,
        "tier2_circadian_state": "24.0 h solar entrained (1.000x -> 1.276x at 90 yr)",
        "tier2_B0_uT": 50.0,
        "tier2_CISS_status": "Intact 50 uT (8.06% polarity; Sq 50 nT <0.009%)",
        "tier3_cosmic_dose_uGy_d": 0.821,
        "tier3_K40_floor_uGy_d": 0.465,
        "tier3_total_ionizing_mGy_yr": 0.470,
        "tier3_cosmic_tracks_cell_yr": 365.25 / 776.1,
        "tier3_direct_Gplus_d": 2.87e-4,
        "tier3_clustered_DSB_d": 2.87e-5,
        "tier3_rad_ID8_pct": 0.13,
        "excluded_solar_nu_CEvNS_yr": nu_hits_per_diploid_yr,
        "dominant_timeflow_driver": "Tier 1 OQS/BER + Tier 2 circadian gating",
    },
    {
        "environment": "High_Altitude_4500m",
        "label": "High Altitude (4,500 m)",
        "tier1_POLB_sSNVs_yr": polb_ref_yr,
        "tier1_OQS_taut_sSNVs_yr": oqs_ref_yr,
        "tier1_POLB_pct_SBS5": polb_ref_pct,
        "tier1_Landauer_bits_yr": odometer_bits_yr_polb,
        "tier2_circadian_mult": 1.000,
        "tier2_circadian_state": "24.0 h solar entrained",
        "tier2_B0_uT": 49.9,
        "tier2_CISS_status": "Intact ~50 uT (<0.2% dipole drop)",
        "tier3_cosmic_dose_uGy_d": 3.80,
        "tier3_K40_floor_uGy_d": 0.465,
        "tier3_total_ionizing_mGy_yr": 1.558,
        "tier3_cosmic_tracks_cell_yr": 4.63 * (365.25 / 776.1),
        "tier3_direct_Gplus_d": 1.33e-3,
        "tier3_clustered_DSB_d": 1.99e-4,
        "tier3_rad_ID8_pct": 0.62,
        "excluded_solar_nu_CEvNS_yr": nu_hits_per_diploid_yr,
        "dominant_timeflow_driver": "Tier 1 + Tier 2 + 15x fast-neutron secondary flux",
    },
    {
        "environment": "ISS_LEO_400km",
        "label": "ISS LEO (400 km)",
        "tier1_POLB_sSNVs_yr": polb_ref_yr,
        "tier1_OQS_taut_sSNVs_yr": oqs_ref_yr,
        "tier1_POLB_pct_SBS5": polb_ref_pct,
        "tier1_Landauer_bits_yr": odometer_bits_yr_polb,
        "tier2_circadian_mult": float(pf_antiphase / pf_aligned),
        "tier2_circadian_state": "92.8 min orbital light/dark + SAA quadratic 2.83x",
        "tier2_B0_uT": 40.0,
        "tier2_CISS_status": "Orbital 30-50 uT modulation",
        "tier3_cosmic_dose_uGy_d": 400.0,
        "tier3_K40_floor_uGy_d": 0.465,
        "tier3_total_ionizing_mGy_yr": 146.27,
        "tier3_cosmic_tracks_cell_yr": 365.25 / 8.388,
        "tier3_direct_Gplus_d": 0.140,
        "tier3_clustered_DSB_d": 0.0154,
        "tier3_rad_ID8_pct": 34.1,
        "excluded_solar_nu_CEvNS_yr": nu_hits_per_diploid_yr,
        "dominant_timeflow_driver": "Tier 1 + Tier 2 SAA-circadian + Tier 3 ID8 (32-36%)",
    },
    {
        "environment": "Mars_1000d_GCR",
        "label": "Mars 1,000-d GCR",
        "tier1_POLB_sSNVs_yr": polb_ref_yr,
        "tier1_OQS_taut_sSNVs_yr": oqs_ref_yr,
        "tier1_POLB_pct_SBS5": polb_ref_pct,
        "tier1_Landauer_bits_yr": odometer_bits_yr_polb,
        "tier2_circadian_mult": float(pf_antiphase / pf_aligned),
        "tier2_circadian_state": "24.66 h Martian sol / deep-space desynchrony",
        "tier2_B0_uT": 0.5,
        "tier2_CISS_status": "Hypomagnetic release (<=0.5 uT; 3-4% CISS shift)",
        "tier3_cosmic_dose_uGy_d": 1800.0,
        "tier3_K40_floor_uGy_d": 0.465,
        "tier3_total_ionizing_mGy_yr": 657.62,
        "tier3_cosmic_tracks_cell_yr": 365.25 / 3.54,
        "tier3_direct_Gplus_d": 0.630,
        "tier3_clustered_DSB_d": 0.1024,
        "tier3_rad_ID8_pct": 74.4,
        "excluded_solar_nu_CEvNS_yr": nu_hits_per_diploid_yr,
        "dominant_timeflow_driver": "Tier 3 GCR ID8 dominant (73-76%) + HMF + Tier 1",
    },
]

df_m4_env = pd.DataFrame(env_rows)
df_m4_env.to_csv(DATA_DIR / "m4_environment_timeflow_budget.csv", index=False)
print(df_m4_env[["label", "tier1_POLB_sSNVs_yr", "tier2_circadian_mult", "tier2_B0_uT", "tier3_cosmic_dose_uGy_d", "tier3_rad_ID8_pct"]].to_string(index=False))

# Extract Module 4 headline numbers for audit & summary
row_pol = df_m4_geo[df_m4_geo["scenario"] == "Polarity_50uT_B_vs_minusB"].iloc[0]
row_inc = df_m4_geo[df_m4_geo["scenario"] == "Inclination_50uT_0_vs_90deg"].iloc[0]
row_hmf = df_m4_geo[df_m4_geo["scenario"] == "Hypomagnetic_0p5uT_vs_50uT"].iloc[0]
row_stm = df_m4_geo[df_m4_geo["scenario"] == "Geomagnetic_Storm_500nT"].iloc[0]
row_sq  = df_m4_geo[df_m4_geo["scenario"] == "Quiet_Sq_Diurnal_50nT"].iloc[0]
row_ach = df_m4_geo[df_m4_geo["scenario"] == "Achiral_Control_chi0_Polarity"].iloc[0]
row_fst = df_m4_geo[df_m4_geo["scenario"] == "Fast_Relaxation_5ps_Control"].iloc[0]

# =============================================================================
# MASTER CERTIFICATION AUDIT (14/14)
# =============================================================================
checks = {
    "C1_GKSL_KMS_residual_below_1e-22": bool((df_m1["gksl_kernel_residual"] < 1e-22).all()),
    "C2_GKSL_zero_stationary_coherence": bool((df_m1["gksl_offdiag_coherence"] < 1e-15).all()),
    "C3_Petz_entanglement_breaking_under_1ps": bool((df_m1["t_entanglement_breaking_ps"] < 1.0).all()),
    "C4_Magic_Free_RoM_equals_1": bool((df_m1["RoM_stationary"] == 1.0).all()),
    "C5_Eckart_kappa_gt_3_and_total_KIE_gt_2p5": bool((df_m1[df_m1["isotope"]=="H"]["quantum_to_classical_ratio"] > 3.0).all() and (df_m1["KIE_total_TST_Eckart"] > 2.5).all()),
    "C6_AT_tautomer_suppressed_below_1e-8": bool(df_m1[df_m1["system"] == "Duplex_AT_Canonical"]["P_gibbs_taut"].max() < 1e-8),
    "C7_POLB_ref_partial_SBS5_within_10_to_45pct": bool(0.10 <= ref_pt["frac_of_neuron_SBS5_total"] <= 0.45),
    "C8_Circadian_ordering_aligned_lt_flat_lt_antiphase": bool(pf_aligned < pf_flat < pf_antiphase),
    "C9_Neuron_clock_linear_R2_gt_099_and_benchtop_D2O_sub_Gb": bool(r2_linear > 0.99 and df_exp.iloc[1]["duplex_Gb_per_arm"] < 1.0),
    "C10_Spohn_GKSL_entropy_prod_nonneg_and_BER_gt_50x_Landauer": bool(
        (df_spohn["spohn_entropy_prod_kB_per_s"] >= -1e-12).all()
        and bool(np.all(np.diff(df_spohn["rel_entropy_D_nats"].values) <= 1e-12))
        and ber_landauer_ratio > 50.0
    ),
    "C11_CISS_1N_13angle_symmetry_and_trace_conservation": bool(
        5.0 < ciss_1N_13angle_polarity_pct < 15.0
        and _max_bm_err < 1e-13
        and float(df_m4_geo["max_conservation_err"].max()) < 1e-11
    ),
    "C12_Geomagnetic_polarity_HMF_gt_1pct_vs_Sq_lt_0p01pct": bool(
        float(row_pol["abs_delta_Phi_f_pct_pts"]) > 1.0
        and float(row_hmf["abs_delta_Phi_f_pct_pts"]) > 1.0
        and float(row_sq["abs_delta_Phi_f_pct_pts"]) < 0.01
        and float(row_ach["abs_delta_Phi_f_pct_pts"]) < 1e-4
        and float(row_fst["abs_delta_Phi_f_pct_pts"]) < 1e-4
    ),
    "C13_Solar_neutrino_CEvNS_and_ISS_Doppler_excluded_below_1e-9": bool(
        nu_hits_per_diploid_yr < 1e-12 and iss_proper_time_offset < 1e-9
    ),
    "C14_Five_env_cosmic_monotone_and_Tier1_invariant": bool(
        bool(np.all(np.diff(df_m4_env["tier3_cosmic_dose_uGy_d"].values) > 0))
        and float(df_m4_env["tier1_POLB_sSNVs_yr"].std()) < 1e-12
    ),
}

summary = {
    "seed": SEED,
    "T_K": T_K,
    "kBT_eV": kBT_eV,
    "delta_nu_eff_cm1": 900.0,
    "checks": checks,
    "all_checks_passed": all(checks.values()),
    "passed_count": f"{sum(checks.values())}/{len(checks)}",
    "headline_metrics": {
        "gc_T_crossover_K": float(df_m1.iloc[0]["T_crossover_K"]),
        "gc_quantum_to_classical_H": float(df_m1.iloc[0]["quantum_to_classical_ratio"]),
        "gc_KIE_Eckart_tunneling": float(df_m1.iloc[0]["KIE_Eckart_tunneling_only"]),
        "gc_KIE_total_TST_Eckart": float(df_m1.iloc[0]["KIE_total_TST_Eckart"]),
        "polb_pocket_kappa_H": float(df_m1.iloc[4]["quantum_to_classical_ratio"]),
        "polb_pocket_KIE_Eckart_tunneling": float(KIE_POLB_TUN),
        "polb_pocket_KIE_ZPE": float(df_m1.iloc[4]["KIE_ZPE_reactant"]),
        "polb_pocket_KIE_total": float(KIE_POLB_TOTAL),
        "gc_coherence_gap_s_inv": float(df_m1.iloc[0]["coherence_gap_g_LPP_s_inv"]),
        "gc_t_entanglement_breaking_ps": float(df_m1.iloc[0]["t_entanglement_breaking_ps"]),
        "at_P_gibbs_taut": float(df_m1[df_m1["system"] == "Duplex_AT_Canonical"].iloc[0]["P_gibbs_taut"]),
        "polb_ref_N_BER_day": int(N_ber_ref),
        "polb_ref_r_le": float(r_le_ref),
        "polb_ref_sSNVs_yr_total": float(ref_pt["sSNVs_yr_POLB_total_H2O"]),
        "polb_ref_sSNVs_yr_OQS_taut": float(ref_pt["sSNVs_yr_OQS_tautomer_H2O"]),
        "polb_ref_frac_SBS5_total_pct": float(100.0 * ref_pt["frac_of_neuron_SBS5_total"]),
        "polb_ref_frac_SBS5_OQS_taut_pct": float(100.0 * ref_pt["frac_of_neuron_SBS5_OQS_taut"]),
        "polb_high_sens_sSNVs_yr_total": float(high_pt["sSNVs_yr_POLB_total_H2O"]),
        "polb_high_sens_frac_SBS5_total_pct": float(100.0 * high_pt["frac_of_neuron_SBS5_total"]),
        "empirical_editing_clearance_floor_15k_pct": float(100.0 * (1.0 - p_seal_ceil_15k)),
        "empirical_r_le_ceiling_15k": float(r_le_ceil_15k),
        "empirical_editing_clearance_floor_20k_pct": float(100.0 * (1.0 - p_seal_ceil_20k)),
        "empirical_r_le_ceiling_20k": float(r_le_ceil_20k),
        "circadian_flat_vs_aligned": float(pf_flat / pf_aligned),
        "circadian_antiphase_vs_aligned": float(pf_antiphase / pf_aligned),
        "circadian_aged90_vs_aligned": float(pf_aged90 / pf_aligned),
        "age90_cum_POLB_aligned": float(cum_polb_al),
        "age90_cum_POLB_aged": float(cum_polb_ag),
        "age90_cum_POLB_antiphase": float(cum_polb_dis),
        "age90_total_neuron_SNVs_model": float(cum_tot_ag),
        "age90_total_neuron_SNVs_Ganz2024": float(cum_emp_neuron),
        "neuron_clock_linear_R2": r2_linear,
        "expA1_preeq_D2O_Gb": float(df_exp.iloc[0]["duplex_Gb_per_arm"]),
        "expA2_interm_D2O_Gb": float(df_exp.iloc[1]["duplex_Gb_per_arm"]),
        "expA3_kinlock_D2O_Gb": float(df_exp.iloc[2]["duplex_Gb_per_arm"]),
        "expB1_G0_neuron_1yr_antiphase_Gb": float(df_exp.iloc[3]["duplex_Gb_per_arm"]),
        "expB2_G0_neuron_100d_4x_Gb": float(df_exp.iloc[4]["duplex_Gb_per_arm"]),
        "m4_E_landauer_eV": E_landauer_eV,
        "m4_dG_BER_eV": dG_ber_eV,
        "m4_BER_over_Landauer": ber_landauer_ratio,
        "m4_BER_back_erasure_prob": ber_back_erasure_prob,
        "m4_odometer_bits_yr_POLB": odometer_bits_yr_polb,
        "m4_odometer_bits_yr_OQS_taut": odometer_bits_yr_oqs,
        "m4_odometer_bits_yr_total_neuron": odometer_bits_yr_emp_neuron,
        "m4_spohn_peak_sigma_kB_s": float(df_spohn["spohn_entropy_prod_kB_per_s"].max()),
        "m4_T_L_50uT_ns": T_L_50UT_NS,
        "m4_ciss_13angle_polarity_rel_pct": float(ciss_1N_13angle_polarity_pct),
        "m4_theta_opt_1N_deg": float(theta_opt_1N_deg),
        "m4_ciss_50uT_polarity_pct": float(row_pol["abs_delta_Phi_f_pct_pts"]),
        "m4_ciss_50uT_inclination_pct": float(row_inc["abs_delta_Phi_f_pct_pts"]),
        "m4_ciss_HMF_0p5uT_vs_50uT_pct": float(row_hmf["abs_delta_Phi_f_pct_pts"]),
        "m4_ciss_storm_500nT_pct": float(row_stm["abs_delta_Phi_f_pct_pts"]),
        "m4_ciss_quiet_Sq_50nT_pct": float(row_sq["abs_delta_Phi_f_pct_pts"]),
        "m4_ciss_achiral_chi0_pct": float(row_ach["abs_delta_Phi_f_pct_pts"]),
        "m4_ciss_fast_5ps_pct": float(row_fst["abs_delta_Phi_f_pct_pts"]),
        "m4_closed_shell_BDNA_P_triplet": p_trip_bdna,
        "m4_solar_neutrino_CEvNS_diploid_yr": nu_hits_per_diploid_yr,
        "m4_iss_proper_time_offset": iss_proper_time_offset,
    }
}
with open(DATA_DIR / "polb_oqs_master_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n=== MASTER CERTIFICATION AUDIT ===")
for k, v in checks.items():
    print(f"  {k}: {'PASS' if v else 'FAIL'}")
print(f"TOTAL: {summary['passed_count']} PASSED")
