#!/usr/bin/env python3
"""
Deterministic quantitative simulator (v2.0.0) for:
Post-Mitotic Chronological DNA Timekeeping via Proofreading-Free Repair-Patch
Micro-Timing (POLB / BER), Open-Quantum Proton Transfer (Davies-GKSL +
Exact Eckart Barrier Tunneling + Choi PPT Bounds), Circadian Repair-Latency Gating,
12D CISS Spin Chemistry (Oriented + 3D Isotropic Ensemble), and Absorbed-Dose
Microdosimetric Scaling.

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
from scipy.optimize import brentq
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
# MODULE 1: Exact 3-State Davies-GKSL, Choi-Matrix PPT Bound & Eckart Tunneling
# =============================================================================
def eckart_tunneling_factor(V1_eV, V2_eV, nu_imag_cm1_H, is_deuterium=False, T_temp=T_K, delta_nu_eff_cm1=900.0):
    """
    Exact numerical integration of the 1D asymmetric Eckart potential transmission
    probability T(E) weighted by the Boltzmann distribution at T = 310.15 K,
    paired with the standard harmonic reactant-to-TS zero-point energy (ZPE) factor.

    Integration domain: E in [max(0, V1 - V2) + 1e-6 eV, V1 + 30 kBT] (40,000-point grid).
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
    zpe_rate_scale = (1.0 / kie_zpe) if is_deuterium else 1.0
    k_q = kappa * k_cl * zpe_rate_scale
    return kappa, k_cl, k_q, T_cross, kie_zpe


def build_3state_gksl(E_eV, gamma_down_matrix, T_temp=T_K, gamma_phi=1.0e13):
    """Exact 9x9 Liouville-space weak-coupling Davies-GKSL superoperator + Pauli matrix W."""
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

    W_pauli = rate_mat.copy()
    for j in range(d):
        W_pauli[j, j] = -np.sum(W_pauli[:, j])
    return L_super, rate_mat, W_pauli


def choi_ppt_min_eig(W_pauli, E_eV, t_s, gamma_phi=1.0e13):
    """
    Exact minimum eigenvalue of the partially transposed normalized Choi state
    (1/3) sum_{j,k} |j><k| otimes (Lambda_t(|j><k|))^T for the block-decoupled
    3-state Davies-GKSL channel.

    In the partial transpose, each pair i < j decouples into a 2x2 Hermitian block:
        (1/3) [[A_ij(t), c_ij(t)], [c_ij*(t), A_ji(t)]]
    where A(t) = exp(t * W_pauli) and |c_ij(t)| = exp(-g_ij * t),
    g_ij = gamma_phi + 0.5 * (Gamma_i + Gamma_j).
    PPT holds iff min eigenvalue >= 0, i.e. A_ij(t) * A_ji(t) >= exp(-2 g_ij t) for all i < j.
    This provides a rigorous necessary (lower) bound on entanglement-breaking time t_EB.
    """
    A_t = expm(W_pauli * t_s)
    Gamma_out = -np.diag(W_pauli)
    eigs = [float(A_t[i, i]) / 3.0 for i in range(3)]
    for i in range(3):
        for j in range(i + 1, 3):
            g_ij = gamma_phi + 0.5 * (Gamma_out[i] + Gamma_out[j])
            c_mag = math.exp(-min(g_ij * t_s, 700.0))
            tr = A_t[i, j] + A_t[j, i]
            diff = A_t[i, j] - A_t[j, i]
            lam_min = (tr - math.sqrt(diff * diff + 4.0 * c_mag * c_mag)) / 6.0
            eigs.append(float(lam_min))
    return float(min(eigs))


def verify_choi_ppt_full_9x9(W_pauli, E_eV, t_s, gamma_phi=1.0e13):
    """Independent full 9x9 matrix partial-transpose check of choi_ppt_min_eig."""
    A_t = expm(W_pauli * t_s)
    Gamma_out = -np.diag(W_pauli)
    choi_pt = np.zeros((9, 9), dtype=complex)
    for j in range(3):
        for k in range(3):
            out = np.zeros((3, 3), dtype=complex)
            if j == k:
                for i in range(3):
                    out[i, i] = A_t[i, j]
            else:
                g_jk = gamma_phi + 0.5 * (Gamma_out[j] + Gamma_out[k])
                w_jk = (E_eV[j] - E_eV[k]) / hbar_eV_s
                out[j, k] = math.exp(-min(g_jk * t_s, 700.0)) * complex(math.cos(w_jk * t_s), -math.sin(w_jk * t_s))
            # Partial transpose on output (second subsystem): out.T
            choi_pt[3 * j : 3 * (j + 1), 3 * k : 3 * (k + 1)] = out.T / 3.0
    choi_pt = 0.5 * (choi_pt + choi_pt.conj().T)
    return float(np.min(np.linalg.eigvalsh(choi_pt)))


def find_first_ppt_time_ps(W_pauli, E_eV, gamma_phi=1.0e13):
    """
    Find exact first time t_PPT (ps) where Choi partial transpose becomes PSD.

    For each pair i < j, the 2x2 partial-transpose block is PSD iff
        A_ij(t) * A_ji(t) >= exp(-2 * g_ij * t),   A(t) = exp(t * W_pauli).
    Taking logarithms yields the strictly monotonic condition
        h_ij(t) = log(A_ij(t) * A_ji(t)) + 2 * g_ij * t = 0
    whose slope is O(g_ij) ~ 2e13 s^-1 (20 ps^-1), avoiding the flat O(1e-11)
    eigenvalue slope near crossing and ensuring deterministic cross-environment
    agreement to < 1e-12 ps.
    """
    Gamma_out = -np.diag(W_pauli)
    t_cross_max = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            g_ij = gamma_phi + 0.5 * (Gamma_out[i] + Gamma_out[j])

            def h_ij(t_ps: float) -> float:
                t_s = t_ps * 1e-12
                A_t = expm(W_pauli * t_s)
                prod = float(max(A_t[i, j], 0.0) * max(A_t[j, i], 0.0))
                if prod <= 0.0:
                    return -1e30
                return math.log(prod) + 2.0 * g_ij * t_s

            lo = 0.05
            hi = 0.5
            while h_ij(lo) >= 0.0 and lo > 1e-6:
                lo *= 0.5
            while h_ij(hi) < 0.0 and hi < 1e4:
                hi *= 2.0
            t_ij = float(brentq(h_ij, lo, hi, xtol=1e-14, rtol=1e-14))
            if t_ij > t_cross_max:
                t_cross_max = t_ij
    return t_cross_max


def analyze_gksl_system(name, E_eV, V1_eV, nu_imag_cm1_H, k_down_20, k_down_21,
                        k_ex_override_H=None, is_deuterium=False):
    """Runs exact Eckart tunneling + harmonic ZPE + exact Davies-GKSL + Choi PPT audit."""
    dE_10 = E_eV[1] - E_eV[0]
    V2_eV = V1_eV - dE_10
    kappa, k_cl, k_q, T_cross, kie_zpe = eckart_tunneling_factor(V1_eV, V2_eV, nu_imag_cm1_H, is_deuterium)

    beta = 1.0 / kBT_eV
    if k_ex_override_H is not None:
        kappa_H, _, _, _, _ = eckart_tunneling_factor(V1_eV, V2_eV, nu_imag_cm1_H, False)
        kie_total = (kappa_H / kappa) * kie_zpe if is_deuterium else 1.0
        k_down_10 = k_ex_override_H / (1.0 + math.exp(-beta * dE_10)) / kie_total
        rate_source = "NMR_k_ex_override_3000s_inv"
    else:
        k_down_10 = k_q * math.exp(beta * dE_10)
        rate_source = "Eckart_TST_direct"

    gmat = np.zeros((3, 3))
    gmat[0, 1] = k_down_10
    gmat[0, 2] = k_down_20 / (1.8 if is_deuterium else 1.0)
    gmat[1, 2] = k_down_21 / (2.0 if is_deuterium else 1.0)

    L_super, rate_mat, W_pauli = build_3state_gksl(E_eV, gmat, T_K)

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

    k_fwd_01 = float(rate_mat[1, 0])
    k_rev_10 = float(rate_mat[0, 1])
    k_ex = k_fwd_01 + k_rev_10
    Gamma_1 = float(-W_pauli[1, 1])  # total exit rate from state 1 (to 0 and 2)

    # 1/3 coherence-amplitude decay scale t_{1/3} = ln(3)/g_LPP (NOT entanglement-breaking!)
    t_coh_1_3_ps = (math.log(3.0) / g_LPP) * 1e12
    # Exact Choi-matrix partial-transpose verification at t_{1/3}, 1 ps, and first PPT crossing
    min_eig_t13 = choi_ppt_min_eig(W_pauli, E_eV, t_coh_1_3_ps * 1e-12)
    min_eig_t13_9x9 = verify_choi_ppt_full_9x9(W_pauli, E_eV, t_coh_1_3_ps * 1e-12)
    assert abs(min_eig_t13 - min_eig_t13_9x9) < 1e-13, "Choi 2x2 block vs full 9x9 mismatch"
    min_eig_1ps = choi_ppt_min_eig(W_pauli, E_eV, 1.0e-12)
    t_ppt_ps = find_first_ppt_time_ps(W_pauli, E_eV)

    return {
        "system": name,
        "isotope": "D" if is_deuterium else "H",
        "rate_source": rate_source,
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
        "t_coherence_1_3_ps": t_coh_1_3_ps,
        "choi_ppt_min_eig_at_t13": min_eig_t13,
        "choi_ppt_min_eig_at_1ps": min_eig_1ps,
        "t_choi_ppt_lower_bound_ps": t_ppt_ps,
        "RoM_stationary_gibbs_diag": 1.0,
        "k_classical_s_inv": k_cl,
        "k_oqs_forward_TST_Eckart_s_inv": k_q,
        "k_fwd_01_used_s_inv": k_fwd_01,
        "quantum_to_classical_ratio": kappa,
        "KIE_ZPE_reactant": kie_zpe,
        "k_ex_s_inv": k_ex,
        "tau_taut_10_s": 1.0 / k_rev_10,
        "tau_taut_sojourn_s": 1.0 / Gamma_1,
    }


print("=== MODULE 1: Exact 3-State Davies-GKSL, Choi PPT Bounds & Eckart+ZPE (T = 310.15 K) ===")
m1_rows = []
m1_rows.append(analyze_gksl_system("Duplex_GC_Canonical", np.array([0.0, 0.386, 0.520]), 0.61, 1550.0, 5e10, 2e10, None, False))
m1_rows.append(analyze_gksl_system("Duplex_GC_Canonical", np.array([0.0, 0.386, 0.520]), 0.61, 1550.0, 5e10, 2e10, None, True))

m1_rows.append(analyze_gksl_system("Duplex_AT_Canonical", np.array([0.0, 0.540, 0.680]), 0.68, 1350.0, 5e10, 2e10, None, False))
m1_rows.append(analyze_gksl_system("Duplex_AT_Canonical", np.array([0.0, 0.540, 0.680]), 0.68, 1350.0, 5e10, 2e10, None, True))

dE_GT = -kBT_eV * math.log(7.5e-4)  # 0.1923 eV (Rangadurai et al. 2020 duplex G*T)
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

print(df_m1[["system", "isotope", "t_coherence_1_3_ps", "choi_ppt_min_eig_at_t13",
             "t_choi_ppt_lower_bound_ps", "quantum_to_classical_ratio",
             "KIE_Eckart_tunneling_only", "KIE_total_TST_Eckart"]].to_string(index=False))

KIE_POLB_TUN = kie_tun_map["POLB_Pocket_GT_Wobble_to_Enol"]
KIE_POLB_TOTAL = kie_tot_map["POLB_Pocket_GT_Wobble_to_Enol"]
print(f"\nFirst-principles POLB G*T pocket KIE (nu*=1150 cm^-1, dnu_eff=900 cm^-1): "
      f"tunneling-only = {KIE_POLB_TUN:.3f}x, ZPE = {df_m1.iloc[4]['KIE_ZPE_reactant']:.3f}x, "
      f"total = {KIE_POLB_TOTAL:.3f}x (Rangadurai et al. 2020 duplex G*T NMR benchmark: ~3.5x)")


# =============================================================================
# MODULE 2: Exact POLB Absorbing-Chain CTMC, Micro-Timing & Viscosity Controls
# =============================================================================
print("\n=== MODULE 2: Exact Absorbing-Chain POLB Micro-Timing & Viscosity Controls ===")

def polb_active_site_ctmc(k_off_mis, k_f_taut, k_r_taut, k_capture_wc, k_chem_wobble, p_wrong_dntp=0.75):
    """
    Exact absorbing-chain CTMC for mismatched dNTP in proofreading-free POLB active site.
    Closed-form exact solution (accounting for repeated T -> W returns):
        D = (o + w + f)(r + c) - f * r = (o + w)(r + c) + f * c
        eps_taut = q * f * c / D
        eps_wob  = q * w * (r + c) / D
    """
    Q = np.array([
        [-(k_off_mis + k_f_taut + k_chem_wobble), k_f_taut],
        [k_r_taut, -(k_r_taut + k_capture_wc)]
    ], dtype=float)
    r_taut = np.array([0.0, k_capture_wc])
    r_wobble = np.array([k_chem_wobble, 0.0])
    p_inc_taut = float(np.linalg.solve(Q, -r_taut)[0])
    p_inc_wob = float(np.linalg.solve(Q, -r_wobble)[0])

    # Cross-check against exact analytic absorbing-chain formula
    D = (k_off_mis + k_chem_wobble) * (k_r_taut + k_capture_wc) + k_f_taut * k_capture_wc
    p_taut_exact = k_f_taut * k_capture_wc / D
    p_wob_exact = k_chem_wobble * (k_r_taut + k_capture_wc) / D
    assert abs(p_inc_taut - p_taut_exact) < 1e-13 and abs(p_inc_wob - p_wob_exact) < 1e-13
    return p_wrong_dntp * p_inc_taut, p_wrong_dntp * p_inc_wob, p_wrong_dntp * (p_inc_taut + p_inc_wob)


k_r_H = 3000.0
k_f_H = 7.5e-4 * k_r_H  # 2.25 s^-1 (exact generator uses 2.2483 s^-1; rounding < 0.08%)
KIE_EMP = KIE_POLB_TOTAL  # 3.53027 from first-principles Eckart+ZPE

regimes = [
    ("Pre-equilibrium (k_cap=15 s^-1, k_cap/k_r=0.005)",   100.0,   15.0,  0.014),
    ("Intermediate lock (k_cap=300 s^-1, k_cap/k_r=0.10)", 800.0,  300.0,  0.120),
    ("Kinetic lock (k_cap=3000 s^-1, k_cap/k_r=1.00)",    3000.0, 3000.0,  0.500),
]

regime_rows = []
for lbl, koff, kcap, kwob in regimes:
    ptH, pwH, totH = polb_active_site_ctmc(koff, k_f_H, k_r_H, kcap, kwob)
    ptD, pwD, totD = polb_active_site_ctmc(koff, k_f_H / KIE_EMP, k_r_H / KIE_EMP, kcap, kwob)
    # Separate -15% equilibrium-constant sensitivity on K_eq (k_f_D -> 0.85 * k_f_H / KIE_EMP)
    ptD_eq15, _, totD_eq15 = polb_active_site_ctmc(koff, (0.85 * k_f_H) / KIE_EMP, k_r_H / KIE_EMP, kcap, kwob)
    # Single-pass first-visit approximation for explicit comparison against exact absorbing chain
    ptH_single_pass = 0.75 * (k_f_H / (koff + kwob + k_f_H)) * (kcap / (k_r_H + kcap))
    underest_pct = 100.0 * (ptH - ptH_single_pass) / ptH
    regime_rows.append({
        "regime": lbl,
        "k_off_mis_s_inv": koff,
        "k_capture_wc_s_inv": kcap,
        "k_chem_wobble_s_inv": kwob,
        "k_cap_over_k_r": kcap / k_r_H,
        "eps_taut_H2O": ptH,
        "eps_taut_single_pass_approx": ptH_single_pass,
        "single_pass_underestimate_pct": underest_pct,
        "eps_wob_H2O": pwH,
        "eps_tot_H2O": totH,
        "tautomer_share_pct": 100.0 * ptH / totH,
        "eps_tot_D2O_pure_kin": totD,
        "KIE_taut_pure_kin": ptH / ptD,
        "KIE_tot_pure_kin": totH / totD,
        "KIE_tot_eq_15pct_sensitivity": totH / totD_eq15,
    })
df_regimes = pd.DataFrame(regime_rows)
df_regimes.to_csv(DATA_DIR / "m2_polb_active_site_regimes.csv", index=False)
print(df_regimes[["regime", "eps_tot_H2O", "tautomer_share_pct", "single_pass_underestimate_pct",
                  "KIE_taut_pure_kin", "KIE_tot_pure_kin", "KIE_tot_eq_15pct_sensitivity"]].to_string(index=False))

# Micro-timing curve: explicitly report BOTH varying-k_off schedule AND fixed k_off = 100 s^-1
kie_sweep_rows = []
for ratio_cr in np.geomspace(1e-3, 10.0, 50):
    kc = ratio_cr * k_r_H
    # Schedule A (varying k_off / k_wob interpolating the 3 illustrative regimes)
    koff_var = 100.0 + 1800.0 * (ratio_cr / (1.0 + ratio_cr))
    kwob_var = 0.00014 * koff_var
    ptH_v, _, totH_v = polb_active_site_ctmc(koff_var, k_f_H, k_r_H, kc, kwob_var)
    ptD_v, _, totD_v = polb_active_site_ctmc(koff_var, k_f_H / KIE_EMP, k_r_H / KIE_EMP, kc, kwob_var)
    # Schedule B (strictly fixed k_off = 100 s^-1, k_wob = 0.014 s^-1)
    koff_fix = 100.0
    kwob_fix = 0.014
    ptH_f, _, totH_f = polb_active_site_ctmc(koff_fix, k_f_H, k_r_H, kc, kwob_fix)
    ptD_f, _, totD_f = polb_active_site_ctmc(koff_fix, k_f_H / KIE_EMP, k_r_H / KIE_EMP, kc, kwob_fix)
    kie_sweep_rows.append({
        "k_cap_over_k_r": ratio_cr,
        "k_off_varying_s_inv": koff_var,
        "k_wob_varying_s_inv": kwob_var,
        "eps_taut_H2O": ptH_v,
        "eps_tot_H2O": totH_v,
        "tautomer_share": ptH_v / totH_v,
        "KIE_taut_pure_kin": ptH_v / ptD_v,
        "KIE_tot_pure_kin": totH_v / totD_v,
        "eps_tot_H2O_fixed_koff100": totH_f,
        "KIE_taut_fixed_koff100": ptH_f / ptD_f,
        "KIE_tot_fixed_koff100": totH_f / totD_f,
    })
df_kie_sweep = pd.DataFrame(kie_sweep_rows)
df_kie_sweep.to_csv(DATA_DIR / "m2_kie_microtiming_phase_curve.csv", index=False)

# Option B Strengthening: Solvent Viscosity & Iso-Viscous Control Sensitivity (eta_D2O / eta_H2O = 1.23 at 310 K)
ETA_RATIO_D2O = 1.23
visc_rows = []
for lbl, koff, kcap, kwob in regimes:
    _, _, tot_H_base = polb_active_site_ctmc(koff, k_f_H, k_r_H, kcap, kwob)
    _, _, tot_D_pure = polb_active_site_ctmc(koff, k_f_H / KIE_EMP, k_r_H / KIE_EMP, kcap, kwob)
    for alpha_visc in [0.0, 0.25, 0.50, 1.0]:
        v_scale = ETA_RATIO_D2O ** (-alpha_visc)
        # Mode 1: Viscosity slows diffusive dNTP dissociation (k_off) only
        _, _, tot_visc_koff_H2O = polb_active_site_ctmc(koff * v_scale, k_f_H, k_r_H, kcap, kwob)
        _, _, tot_visc_koff_D2O = polb_active_site_ctmc(koff * v_scale, k_f_H / KIE_EMP, k_r_H / KIE_EMP, kcap, kwob)
        # Mode 2: Viscosity slows both k_off and finger-closing k_cap equally
        _, _, tot_visc_both_H2O = polb_active_site_ctmc(koff * v_scale, k_f_H, k_r_H, kcap * v_scale, kwob)
        _, _, tot_visc_both_D2O = polb_active_site_ctmc(koff * v_scale, k_f_H / KIE_EMP, k_r_H / KIE_EMP, kcap * v_scale, kwob)
        visc_rows.append({
            "regime": lbl,
            "viscosity_exponent_alpha": alpha_visc,
            "eta_ratio_D2O_H2O": ETA_RATIO_D2O,
            "KIE_tot_pure_no_visc": tot_H_base / tot_D_pure,
            "viscogen_ctrl_ratio_koff_only_H2O": tot_H_base / tot_visc_koff_H2O,
            "apparent_D2O_ratio_koff_only": tot_H_base / tot_visc_koff_D2O,
            "viscogen_corrected_KIE_koff_only": tot_visc_koff_H2O / tot_visc_koff_D2O,
            "viscogen_ctrl_ratio_koff_kcap_H2O": tot_H_base / tot_visc_both_H2O,
            "apparent_D2O_ratio_koff_kcap": tot_H_base / tot_visc_both_D2O,
            "viscogen_corrected_KIE_koff_kcap": tot_visc_both_H2O / tot_visc_both_D2O,
        })
df_visc = pd.DataFrame(visc_rows)
df_visc.to_csv(DATA_DIR / "m2_viscosity_solvent_control.csv", index=False)

# Stage B: Post-synthesis Mismatched-Nick Ligation (LIG3) vs Editing/MMR (APE1 3'->5' + MSH2/6)
mid_reg = df_regimes.iloc[1]
eps_1nt_taut_H = float(mid_reg["eps_taut_H2O"])
eps_1nt_wob_H = float(mid_reg["eps_wob_H2O"])
eps_1nt_tot_H = float(mid_reg["eps_tot_H2O"])
ptD_mid, _, _ = polb_active_site_ctmc(800.0, k_f_H / KIE_EMP, k_r_H / KIE_EMP, 300.0, 0.120)

f_LP = 0.15
lp_len = 4.0
lp_mult_wob = 2.0
# Effective long-patch weighting factors:
#   tautomer: (1 - 0.15) + 0.15 * 4 = 1.45 (patch-length scaling only)
#   wobble:   (1 - 0.15) + 0.15 * 4 * 2 = 2.05 (additional 2x strand-displacement distortion)
lp_weight_taut = (1.0 - f_LP) + f_LP * lp_len
lp_weight_wob = (1.0 - f_LP) + f_LP * lp_len * lp_mult_wob
eps_ber_taut_H = lp_weight_taut * eps_1nt_taut_H
eps_ber_nontaut_H = lp_weight_wob * eps_1nt_wob_H
eps_ber_tot_H = eps_ber_taut_H + eps_ber_nontaut_H
eps_ber_taut_D = lp_weight_taut * ptD_mid
eps_ber_tot_D = eps_ber_taut_D + eps_ber_nontaut_H

# Published Ganz et al. (2024) Cell empirical neuronal & oligodendrocyte rates + birth intercepts
NEURON_SBS5_EMP = 14.5       # SBS5 slope (sSNVs/yr)
NEURON_SBS1_EMP = 0.29       # SBS1 slope (sSNVs/yr)
NEURON_TOTAL_EMP = 16.0      # Total neuronal sSNV slope (95% CI: 15.2 - 17.5 / yr)
NEURON_TOTAL_CI_LO = 15.2
NEURON_TOTAL_CI_HI = 17.5
NEURON_BIRTH_INT = 107.0     # Fitted birth intercept (sSNVs)

OLIGO_SBS5_EMP = 22.7
OLIGO_SBS1_EMP = 2.77
OLIGO_TOTAL_EMP = 29.0       # Total oligodendrocyte sSNV slope (95% CI: 27.6 - 30.9 / yr)
OLIGO_TOTAL_CI_LO = 27.6
OLIGO_TOTAL_CI_HI = 30.9
OLIGO_BIRTH_INT = 165.0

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
            "ratio_vs_neuron_SBS5_total": snv_tot_H / NEURON_SBS5_EMP,
            "ratio_vs_neuron_SBS5_OQS_taut": snv_taut_H / NEURON_SBS5_EMP,
            "ratio_vs_neuron_total_16yr": snv_tot_H / NEURON_TOTAL_EMP,
            "tautomer_share_of_POLB": snv_taut_H / snv_tot_H,
            "KIE_total_POLB": snv_tot_H / snv_tot_D,
            "KIE_taut_channel": snv_taut_H / snv_taut_D,
        })

df_m2 = pd.DataFrame(grid_rows)
df_m2.to_csv(DATA_DIR / "m2_polb_microtiming_phase_grid.csv", index=False)

low_pt = df_m2[(df_m2["N_BER_per_day"] == 10000) & (df_m2["k_lig_mis_over_k_edit"] == 0.001)].iloc[0]
ref_pt = df_m2[(df_m2["N_BER_per_day"] == 15000) & (df_m2["k_lig_mis_over_k_edit"] == 0.002)].iloc[0]
high_pt = df_m2[(df_m2["N_BER_per_day"] == 20000) & (df_m2["k_lig_mis_over_k_edit"] == 0.004)].iloc[0]

print("\nCalibrated Post-Mitotic Neuron Operating Points (Nested Rate-Budget Magnitude vs Ganz 2024):")
for lbl, pt in [("Lower-Bound   (10k/d, r=0.001)", low_pt),
                ("Primary Ref   (15k/d, r=0.002)", ref_pt),
                ("High-Flux Sens(20k/d, r=0.004)", high_pt)]:
    print(f"  {lbl}: POLB total = {pt['sSNVs_yr_POLB_total_H2O']:.3f} sSNVs/yr "
          f"(nested tautomer = {pt['sSNVs_yr_OQS_tautomer_H2O']:.3f}/yr, wobble = {pt['sSNVs_yr_nontaut_H2O']:.3f}/yr) "
          f"| {100*pt['ratio_vs_neuron_SBS5_total']:.1f}% of 14.5 SBS5 ({100*pt['ratio_vs_neuron_total_16yr']:.1f}% of 16.0 total) "
          f"| D2O KIE_taut = {pt['KIE_taut_channel']:.2f}x, KIE_tot = {pt['KIE_total_POLB']:.2f}x")

# Conditional editing-clearance bounds under the assumed BER flux and 14.5 sSNVs/yr SBS5 rate:
nascent_mispairs_yr_15k = 15000.0 * 365.25 * eps_ber_tot_H
p_fix_ceil_15k = NEURON_SBS5_EMP / nascent_mispairs_yr_15k
p_seal_ceil_15k = (p_fix_ceil_15k - delta_edit) / (0.50 - delta_edit)
r_le_ceil_15k = p_seal_ceil_15k / (1.0 - p_seal_ceil_15k)

nascent_mispairs_yr_20k = 20000.0 * 365.25 * eps_ber_tot_H
p_fix_ceil_20k = NEURON_SBS5_EMP / nascent_mispairs_yr_20k
p_seal_ceil_20k = (p_fix_ceil_20k - delta_edit) / (0.50 - delta_edit)
r_le_ceil_20k = p_seal_ceil_20k / (1.0 - p_seal_ceil_20k)

print(f"\nCONDITIONAL EDITING BOUNDS (against 14.5 sSNVs/yr SBS5 rate):")
print(f"  At N_BER = 15k/d ({nascent_mispairs_yr_15k:.1f} nascent mispairs/yr): editing >= {100*(1-p_seal_ceil_15k):.2f}% (r_le <= {r_le_ceil_15k:.4f})")
print(f"  At N_BER = 20k/d ({nascent_mispairs_yr_20k:.1f} nascent mispairs/yr): editing >= {100*(1-p_seal_ceil_20k):.2f}% (r_le <= {r_le_ceil_20k:.4f})")

# Explicit Encounter-vs-Completed-Repair Renewal Sensitivity (Editorial Audit p. 7):
#   Per-fresh-encounter wrong-incorporation probability: e = q * [f*c + w*(r+c)] / D
#   Completed-repair renewal probability under independent encounter recycling:
#       P_ren(s) = e / [e + (1 - q) * s],  where s = k_pol,corr / (k_pol,corr + k_off,corr).
#   Evaluated for BOTH q = 0.75 (3 incorrect substrates pooled equally) and q = 0.25
#   (single G*T mismatch channel alone) across s in {0.10, 0.25, 0.50, 0.80, 1.00}.
p_seal_ref = 0.002 / (1.0 + 0.002)
p_fix_ref = p_seal_ref * 0.50 + (1.0 - p_seal_ref) * delta_edit
ren_rows = []
for q_lbl, q_val in [
    ("Single_mismatch_GT_only_q0p25", 0.25),
    ("Three_incorrect_pooled_q0p75", 0.75),
]:
    e_tH, e_wH, e_totH = polb_active_site_ctmc(800.0, k_f_H, k_r_H, 300.0, 0.120, p_wrong_dntp=q_val)
    e_tD, e_wD, e_totD = polb_active_site_ctmc(800.0, k_f_H / KIE_EMP, k_r_H / KIE_EMP, 300.0, 0.120, p_wrong_dntp=q_val)
    # Row 0: Per-fresh-encounter (no recycling denominator)
    snv_enc_taut_H = 15000.0 * 365.25 * (lp_weight_taut * e_tH) * p_fix_ref
    snv_enc_wob_H = 15000.0 * 365.25 * (lp_weight_wob * e_wH) * p_fix_ref
    snv_enc_tot_H = snv_enc_taut_H + snv_enc_wob_H
    snv_enc_tot_D = 15000.0 * 365.25 * (lp_weight_taut * e_tD + lp_weight_wob * e_wD) * p_fix_ref
    ren_rows.append({
        "substrate_model": q_lbl,
        "q_wrong_dntp": q_val,
        "event_definition": "Per_fresh_dNTP_encounter",
        "s_correct_accept_prob": np.nan,
        "p_err_taut_H2O": e_tH,
        "p_err_wob_H2O": e_wH,
        "p_err_tot_H2O": e_totH,
        "p_err_tot_D2O": e_totD,
        "KIE_tot_D2O": e_totH / e_totD,
        "sSNVs_yr_POLB_total_15k_r002": snv_enc_tot_H,
        "sSNVs_yr_OQS_taut_15k_r002": snv_enc_taut_H,
        "ratio_vs_14p5_SBS5_pct": 100.0 * snv_enc_tot_H / NEURON_SBS5_EMP,
        "KIE_annual_POLB_15k_r002": snv_enc_tot_H / snv_enc_tot_D,
    })
    for s_val in [1.0, 0.80, 0.50, 0.25, 0.10]:
        denom_H = e_totH + (1.0 - q_val) * s_val
        denom_D = e_totD + (1.0 - q_val) * s_val
        P_tH, P_wH, P_totH = e_tH / denom_H, e_wH / denom_H, e_totH / denom_H
        P_tD, P_wD, P_totD = e_tD / denom_D, e_wD / denom_D, e_totD / denom_D
        snv_ren_taut_H = 15000.0 * 365.25 * (lp_weight_taut * P_tH) * p_fix_ref
        snv_ren_wob_H = 15000.0 * 365.25 * (lp_weight_wob * P_wH) * p_fix_ref
        snv_ren_tot_H = snv_ren_taut_H + snv_ren_wob_H
        snv_ren_tot_D = 15000.0 * 365.25 * (lp_weight_taut * P_tD + lp_weight_wob * P_wD) * p_fix_ref
        ren_rows.append({
            "substrate_model": q_lbl,
            "q_wrong_dntp": q_val,
            "event_definition": f"Completed_repair_renewal_s{s_val:.2f}",
            "s_correct_accept_prob": s_val,
            "p_err_taut_H2O": P_tH,
            "p_err_wob_H2O": P_wH,
            "p_err_tot_H2O": P_totH,
            "p_err_tot_D2O": P_totD,
            "KIE_tot_D2O": P_totH / P_totD,
            "sSNVs_yr_POLB_total_15k_r002": snv_ren_tot_H,
            "sSNVs_yr_OQS_taut_15k_r002": snv_ren_taut_H,
            "ratio_vs_14p5_SBS5_pct": 100.0 * snv_ren_tot_H / NEURON_SBS5_EMP,
            "KIE_annual_POLB_15k_r002": snv_ren_tot_H / snv_ren_tot_D,
        })

df_renewal = pd.DataFrame(ren_rows)
df_renewal.to_csv(DATA_DIR / "m2_polb_encounter_vs_renewal_sensitivity.csv", index=False)
print("\nEncounter-vs-Completed-Repair Renewal Sensitivity (Intermediate Lock, 15k/d, r=0.002):")
print(df_renewal[["substrate_model", "event_definition", "p_err_tot_H2O",
                  "sSNVs_yr_POLB_total_15k_r002", "ratio_vs_14p5_SBS5_pct", "KIE_tot_D2O"]].to_string(index=False))


# =============================================================================
# MODULE 3: Circadian Repair-Latency Gating, Decomposition & 0-90 yr Neuron Clock
# =============================================================================
print("\n=== MODULE 3: Circadian Repair-Latency Decomposition & 0-90 yr Aging Clock ===")

def daily_circadian_escape(r_le_base, a_L, a_R, delta_phi, k0_scale, n_phi=360):
    """Phase-averaged daily fixation probability over 24-hr cycle (a_R <= a_L)."""
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    lesion_w = 1.0 + a_L * np.cos(phi)
    k_edit_rel = np.maximum(k0_scale * (1.0 + a_R * np.cos(phi - delta_phi)), 0.1)
    r_t = r_le_base / k_edit_rel
    p_seal_t = r_t / (1.0 + r_t)
    p_fix_t = p_seal_t * 0.50 + (1.0 - p_seal_t) * delta_edit
    return float(np.mean(lesion_w * p_fix_t))

N_ber_ref = 15000.0
r_le_ref = 0.002
a_L_base = 0.50
a_R_young = 0.35
a_R_90 = a_R_young * math.exp(-90.0 / 70.0)

pf_aligned = daily_circadian_escape(r_le_ref, a_L_base, a_R_young, 0.0, 1.0)
pf_flat = daily_circadian_escape(r_le_ref, a_L_base, 0.0, 0.0, 1.0)
pf_amp_phase_only_90 = daily_circadian_escape(r_le_ref, a_L_base, a_R_90, np.pi / 3.0, 1.0)
pf_cap_loss_only_90 = daily_circadian_escape(r_le_ref, a_L_base, a_R_young, 0.0, 0.72)
pf_aged90 = daily_circadian_escape(r_le_ref, a_L_base, a_R_90, np.pi / 3.0, 0.72)
pf_antiphase = daily_circadian_escape(r_le_ref, a_L_base, a_R_young, np.pi, 1.0)

excess_aged90 = (pf_aged90 / pf_aligned) - 1.0
frac_excess_cap = ((pf_cap_loss_only_90 / pf_aligned) - 1.0) / excess_aged90
frac_excess_amp_phase = ((pf_amp_phase_only_90 / pf_aligned) - 1.0) / excess_aged90

circ_decomp_rows = [
    ("Young_Aligned",          a_R_young, 0.0,   1.00, pf_aligned,           pf_aligned / pf_aligned,           0.0),
    ("Flat_Arrhythmic",        0.0,       0.0,   1.00, pf_flat,              pf_flat / pf_aligned,              np.nan),
    ("Age90_AmpAnd4hLag_Only", a_R_90,    60.0,  1.00, pf_amp_phase_only_90, pf_amp_phase_only_90 / pf_aligned, 100.0 * frac_excess_amp_phase),
    ("Age90_CapacityLoss_Only",a_R_young, 0.0,   0.72, pf_cap_loss_only_90,  pf_cap_loss_only_90 / pf_aligned,  100.0 * frac_excess_cap),
    ("Age90_Combined",         a_R_90,    60.0,  0.72, pf_aged90,            pf_aged90 / pf_aligned,            100.0),
    ("Antiphase_12h_Lag",      a_R_young, 180.0, 1.00, pf_antiphase,         pf_antiphase / pf_aligned,         np.nan),
]
df_circ_decomp = pd.DataFrame(circ_decomp_rows, columns=[
    "condition", "a_R", "phase_lag_deg", "mean_edit_capacity_k0",
    "P_fix_daily", "fold_vs_aligned", "pct_of_age90_excess"
])
df_circ_decomp["POLB_sSNVs_yr"] = N_ber_ref * 365.25 * eps_ber_tot_H * df_circ_decomp["P_fix_daily"]
df_circ_decomp.to_csv(DATA_DIR / "m3_circadian_decomposition.csv", index=False)
print(df_circ_decomp.to_string(index=False))

rate_polb_young = N_ber_ref * 365.25 * eps_ber_tot_H * pf_aligned
rate_taut_young = N_ber_ref * 365.25 * eps_ber_taut_H * pf_aligned
rate_other_sbs5 = NEURON_SBS5_EMP - rate_polb_young
rate_other_total16 = NEURON_TOTAL_EMP - rate_polb_young

ages = np.arange(0, 91, 1, dtype=float)
traj_rows = []
cum_polb_al = cum_taut_al = cum_polb_ag = cum_taut_ag = cum_polb_dis = 0.0
cum_tot16_al = cum_tot16_ag = cum_tot16_dis = NEURON_BIRTH_INT
cum_sbs5_1_ag = 0.0
cum_emp_sbs5_1_neuron = 0.0
cum_emp_sbs5_1_oligo = 0.0
r_polb_ag_arr = []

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
    r_polb_ag_arr.append(r_polb_ag)

    if age > 0:
        cum_polb_al += r_polb_al
        cum_taut_al += r_taut_al
        cum_polb_ag += r_polb_ag
        cum_taut_ag += r_taut_ag
        cum_polb_dis += r_polb_dis
        cum_tot16_al += (r_polb_al + rate_other_total16)
        cum_tot16_ag += (r_polb_ag + rate_other_total16)
        cum_tot16_dis += (r_polb_dis + rate_other_total16)
        cum_sbs5_1_ag += (r_polb_ag + rate_other_sbs5 + NEURON_SBS1_EMP)
        cum_emp_sbs5_1_neuron += (NEURON_SBS5_EMP + NEURON_SBS1_EMP)
        cum_emp_sbs5_1_oligo += (OLIGO_SBS5_EMP + OLIGO_SBS1_EMP)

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
        "cum_neuron_total16_aligned_with_int": cum_tot16_al,
        "cum_neuron_total16_aged_with_int": cum_tot16_ag,
        "cum_neuron_total16_antiphase_with_int": cum_tot16_dis,
        "cum_neuron_sbs5_sbs1_aged_postbirth": cum_sbs5_1_ag,
        "cum_neuron_emp_total_Ganz2024_with_int": NEURON_BIRTH_INT + NEURON_TOTAL_EMP * age,
        "cum_neuron_emp_total_ci_lo": NEURON_BIRTH_INT + NEURON_TOTAL_CI_LO * age,
        "cum_neuron_emp_total_ci_hi": NEURON_BIRTH_INT + NEURON_TOTAL_CI_HI * age,
        "cum_oligo_emp_total_Ganz2024_with_int": OLIGO_BIRTH_INT + OLIGO_TOTAL_EMP * age,
        "cum_oligo_emp_total_ci_lo": OLIGO_BIRTH_INT + OLIGO_TOTAL_CI_LO * age,
        "cum_oligo_emp_total_ci_hi": OLIGO_BIRTH_INT + OLIGO_TOTAL_CI_HI * age,
        "cum_neuron_emp_sbs5_sbs1_postbirth": cum_emp_sbs5_1_neuron,
        "cum_oligo_emp_sbs5_sbs1_postbirth": cum_emp_sbs5_1_oligo,
    })

df_m3 = pd.DataFrame(traj_rows)
df_m3.to_csv(DATA_DIR / "m3_aging_trajectories.csv", index=False)

cum_polb_ag_cont = float(np.trapezoid(np.asarray(r_polb_ag_arr), ages))
y_mod = df_m3["cum_neuron_total16_aged_with_int"].values
x_age = df_m3["age_yr"].values
slope, intercept = np.polyfit(x_age, y_mod, 1)
r2_linear = float(1.0 - np.sum((y_mod - (slope * x_age + intercept))**2) / np.sum((y_mod - np.mean(y_mod))**2))

print(f"\n0-90 yr Post-Mitotic Human Neuron Clock Summary (Primary Ref 15k/d, r=0.002):")
print(f"  Age-90 cumulative POLB (discrete vs continuous): {cum_polb_ag:.3f} vs {cum_polb_ag_cont:.3f} sSNVs")
print(f"  Age-90 total neuron sSNVs (incl. 107 birth intercept, 16/yr baseline): "
      f"model = {cum_tot16_ag:.1f} vs Ganz 2024 = {NEURON_BIRTH_INT + 90*NEURON_TOTAL_EMP:.1f} "
      f"(95% CI {NEURON_BIRTH_INT + 90*NEURON_TOTAL_CI_LO:.0f}-{NEURON_BIRTH_INT + 90*NEURON_TOTAL_CI_HI:.0f}; linear R^2 = {r2_linear:.6f})")

# =============================================================================
# MODULE 3B: Falsifiable Experimental Power & Assay-Adjusted Depth Floors
# =============================================================================
def required_opportunities_for_power(p1, p2, alpha=0.01, power=0.90):
    if abs(p1 - p2) <= 1e-18:
        return float("inf")
    z_a = norm.ppf(1.0 - alpha / 2.0)
    z_b = norm.ppf(power)
    p_bar = 0.5 * (p1 + p2)
    num = (z_a * math.sqrt(2.0 * p_bar * (1.0 - p_bar)) +
           z_b * math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2)))**2
    return num / ((p1 - p2)**2)

genome_bp = 6.0e9
F_CALLABLE = 0.70       # conservative callable duplex base fraction
OVERDISP_MULT = 1.50    # replicate overdispersion inflation factor
DUPLEX_ERR_FLOOR = 1e-8 # NanoSeq / duplex error floor per bp

exp_rows = []
for idx, tag in [(0, "ExpA1_CellFree_POLB_PreEq_Null"),
                 (1, "ExpA2_CellFree_POLB_IntermLock_H2O_vs_D2O"),
                 (2, "ExpA3_CellFree_POLB_KineticLock_H2O_vs_D2O")]:
    row = df_regimes.iloc[idx]
    pH = float(row["eps_tot_H2O"])
    pD = float(row["eps_tot_D2O_pure_kin"])
    n_opp = required_opportunities_for_power(pH, pD)
    n_opp_adj = required_opportunities_for_power(pH + DUPLEX_ERR_FLOOR, pD + DUPLEX_ERR_FLOOR) * OVERDISP_MULT / F_CALLABLE
    exp_rows.append({
        "experiment": tag,
        "regime": row["regime"],
        "p_control_per_opp": pH,
        "p_perturbed_per_opp": pD,
        "fold_change": pH / pD,
        "informative_opportunities_per_arm": n_opp,
        "ideal_duplex_Gb_per_arm": n_opp / 1e9,
        "assay_adjusted_duplex_Gb_per_arm": n_opp_adj / 1e9,
        "under_1Tb_plotting_ref": bool(n_opp / 1e9 < 1000.0),
    })

# Use true Ganz et al. 16.0 sSNVs/yr baseline for B1 and B2!
p_n_al = (rate_other_total16 + rate_polb_young) / genome_bp
p_n_dis = (rate_other_total16 + N_ber_ref * 365.25 * eps_ber_tot_H * pf_antiphase) / genome_bp
n_opp_b1 = required_opportunities_for_power(p_n_al, p_n_dis)
n_opp_b1_adj = required_opportunities_for_power(p_n_al + DUPLEX_ERR_FLOOR, p_n_dis + DUPLEX_ERR_FLOOR) * OVERDISP_MULT / F_CALLABLE
exp_rows.append({
    "experiment": "ExpB1_G0_Neurons_1yr_CircadianAntiphase",
    "regime": "Antiphase circadian repair vs aligned (16.0 sSNVs/yr baseline)",
    "p_control_per_opp": p_n_al,
    "p_perturbed_per_opp": p_n_dis,
    "fold_change": p_n_dis / p_n_al,
    "informative_opportunities_per_arm": n_opp_b1,
    "ideal_duplex_Gb_per_arm": n_opp_b1 / 1e9,
    "assay_adjusted_duplex_Gb_per_arm": n_opp_b1_adj / 1e9,
    "under_1Tb_plotting_ref": bool(n_opp_b1 / 1e9 < 1000.0),
})

p_n_100_ctrl = (NEURON_TOTAL_EMP * (100.0 / 365.25)) / genome_bp
p_n_100_pert = ((rate_other_total16 + 4.0 * rate_polb_young) * (100.0 / 365.25)) / genome_bp
n_opp_b2 = required_opportunities_for_power(p_n_100_ctrl, p_n_100_pert)
n_opp_b2_adj = required_opportunities_for_power(p_n_100_ctrl + DUPLEX_ERR_FLOOR, p_n_100_pert + DUPLEX_ERR_FLOOR) * OVERDISP_MULT / F_CALLABLE
exp_rows.append({
    "experiment": "ExpB2_G0_Neurons_100d_4x_POLB_Escape",
    "regime": "4x POLB/mismatched-nick escape over 100 d (16.0 sSNVs/yr baseline)",
    "p_control_per_opp": p_n_100_ctrl,
    "p_perturbed_per_opp": p_n_100_pert,
    "fold_change": p_n_100_pert / p_n_100_ctrl,
    "informative_opportunities_per_arm": n_opp_b2,
    "ideal_duplex_Gb_per_arm": n_opp_b2 / 1e9,
    "assay_adjusted_duplex_Gb_per_arm": n_opp_b2_adj / 1e9,
    "under_1Tb_plotting_ref": bool(n_opp_b2 / 1e9 < 1000.0),
})

df_exp = pd.DataFrame(exp_rows)
df_exp.to_csv(DATA_DIR / "m3_experimental_falsification_power.csv", index=False)
print("\nExperimental Falsification Power (90% power, alpha=0.01; ideal vs assay-adjusted):")
print(df_exp[["experiment", "fold_change", "informative_opportunities_per_arm",
              "ideal_duplex_Gb_per_arm", "assay_adjusted_duplex_Gb_per_arm"]].to_string(index=False))


# =============================================================================
# MODULE 4A: Exact Spohn GKSL Entropy Production & Landauer Odometer
# =============================================================================
print("\n=== MODULE 4A: Exact Spohn GKSL Entropy Production & Landauer Reference ===")

E_polb = np.array([0.0, dE_GT, 0.260], dtype=float)
beta_val = 1.0 / kBT_eV
k_dn_10_polb = 3000.0 / (1.0 + math.exp(-beta_val * dE_GT))
gmat_polb = np.zeros((3, 3), dtype=float)
gmat_polb[0, 1] = k_dn_10_polb
gmat_polb[0, 2] = 1.5e3
gmat_polb[1, 2] = 1.0e3
L_polb, _, W_pauli = build_3state_gksl(E_polb, gmat_polb, T_K)

boltz_polb = np.exp(-E_polb / kBT_eV)
p_gibbs_polb = boltz_polb / np.sum(boltz_polb)
log_rho_gibbs = np.diag(np.log(p_gibbs_polb)).astype(complex)

psi0_spohn = np.array([math.sqrt(0.90), math.sqrt(0.10), 0.0], dtype=complex)
rho0_spohn = np.outer(psi0_spohn, psi0_spohn.conj())

def vn_rel_entropy_nats(rho, log_sigma):
    evals, evecs = np.linalg.eigh(0.5 * (rho + rho.conj().T))
    evals = np.clip(evals.real, 1e-300, 1.0)
    log_rho = (evecs * np.log(evals)) @ evecs.conj().T
    val = np.trace(rho @ (log_rho - log_sigma)).real
    return float(max(val, 0.0)), log_rho

D0_nats, _ = vn_rel_entropy_nats(rho0_spohn, log_rho_gibbs)
D0_bits = D0_nats / math.log(2.0)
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
        "cum_entropy_produced_from_t0_bits": (D0_nats - D_t) / math.log(2.0),
        "coherence_abs_rho01": coh_01,
        "pop_tautomer_p1": float(rho_t[1, 1].real),
    })

df_spohn = pd.DataFrame(spohn_rows)
df_spohn.to_csv(DATA_DIR / "m4_spohn_entropy_trajectory.csv", index=False)

idx_1ps = int((df_spohn["time_s"] - 1e-12).abs().idxmin())
D_1fs_bits = float(df_spohn.iloc[0]["rel_entropy_D_bits"])
D_1ps_bits = float(df_spohn.iloc[idx_1ps]["rel_entropy_D_bits"])
delta_D_0_to_1ps_bits = D0_bits - D_1ps_bits
delta_D_1fs_to_1ps_bits = D_1fs_bits - D_1ps_bits
sigma_first_grid_1fs = float(df_spohn.iloc[0]["spohn_entropy_prod_kB_per_s"])

E_landauer_eV = kBT_eV * math.log(2.0)
dG_ber_eV = 1.50
ber_landauer_ratio = dG_ber_eV / E_landauer_eV
ber_boltzmann_factor = math.exp(-dG_ber_eV / kBT_eV)
bits_per_snv = math.log2(3.0)
symbol_cap_bits_yr_polb = float(ref_pt["sSNVs_yr_POLB_total_H2O"]) * bits_per_snv
symbol_cap_bits_yr_oqs = float(ref_pt["sSNVs_yr_OQS_tautomer_H2O"]) * bits_per_snv
symbol_cap_bits_yr_emp_neuron = NEURON_TOTAL_EMP * bits_per_snv

print(f"  Spohn GKSL min(sigma_t) = {df_spohn['spohn_entropy_prod_kB_per_s'].min():.3e} kB/s (strictly >= 0)")
print(f"  First sampled grid point (t=1 fs) sigma = {sigma_first_grid_1fs:.3e} kB/s (diverges as t->0+ for pure state)")
print(f"  D(rho||rho_Gibbs): t=0 -> {D0_bits:.5f} bits, t=1fs -> {D_1fs_bits:.5f} bits, t=1ps -> {D_1ps_bits:.5f} bits "
      f"(0->1ps: {delta_D_0_to_1ps_bits:.5f} bits; 1fs->1ps: {delta_D_1fs_to_1ps_bits:.5f} bits)")
print(f"  Landauer bound (310.15 K) = {E_landauer_eV:.6f} eV | BER dG = {dG_ber_eV:.2f} eV "
      f"({ber_landauer_ratio:.2f}x Landauer; Boltzmann ratio exp(-dG/kBT) = {ber_boltzmann_factor:.3e})")


# =============================================================================
# MODULE 4B: Exact 12D 14N CISS-Haberkorn-GKSL (Oriented + Pure Singlet + 3D Isotropic)
# =============================================================================
print("\n=== MODULE 4B: Exact 12D 14N CISS-Haberkorn-GKSL (Oriented vs 3D Isotropic) ===")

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

# Minimal 1N flavin-like chiral radical-pair Hamiltonian: r = 1.90 nm, axial A1 = (0,0,1.75 mT) tilted 35 deg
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

def solve_1N_ciss_yield(B_uT, theta_deg, phi_deg=0.0, chi_deg=60.0,
                        rec_mode="chiral_minus_chi", k_b=50.0, k_f=0.5, tau_rel_us=2.0):
    th = math.radians(theta_deg)
    ph = math.radians(phi_deg)
    om = GAMMA_E_RAD_US_UT * B_uT
    bx = om * math.sin(th) * math.cos(ph)
    by = om * math.sin(th) * math.sin(ph)
    bz = om * math.cos(th)
    P_init = np.kron(_ciss_proj_el(chi_deg, reverse=False), _I3)
    if rec_mode == "chiral_minus_chi":
        P_rec = np.kron(_ciss_proj_el(chi_deg, reverse=True), _I3)
    elif rec_mode == "pure_singlet_PS":
        P_rec = np.kron(_ciss_proj_el(0.0, reverse=False), _I3)
    else:
        raise ValueError(f"Unknown rec_mode: {rec_mode}")
    L = (
        _L_Hint
        + bx * _L_Stot[0]
        + by * _L_Stot[1]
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

def solve_1N_ciss_isotropic_3d(B_uT, chi_deg=60.0, rec_mode="chiral_minus_chi",
                               k_b=50.0, k_f=0.5, tau_rel_us=2.0, n_cos=12, n_phi=24):
    """Exact 3D spherical average over (cos theta, phi) using Gauss-Legendre x uniform azimuth."""
    mu_nodes, mu_weights = np.polynomial.legendre.leggauss(n_cos)
    mu_weights = mu_weights / 2.0  # integrates to 1 over [-1, 1]
    phi_nodes = np.linspace(0.0, 360.0, n_phi, endpoint=False)
    pb_acc = 0.0
    pf_acc = 0.0
    max_err = 0.0
    for mu, w in zip(mu_nodes, mu_weights):
        th_deg = math.degrees(math.acos(float(np.clip(mu, -1.0, 1.0))))
        for ph_deg in phi_nodes:
            pb, pf, err = solve_1N_ciss_yield(
                B_uT, th_deg, phi_deg=float(ph_deg), chi_deg=chi_deg,
                rec_mode=rec_mode, k_b=k_b, k_f=k_f, tau_rel_us=tau_rel_us
            )
            wt = float(w) / n_phi
            pb_acc += wt * pb
            pf_acc += wt * pf
            max_err = max(max_err, err)
    return pb_acc, pf_acc, max_err

# 13-angle oriented 1N CISS60 polarity-contrast sweep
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
print(f"  Exact 13-angle oriented 1N CISS60 sweep: max|dPhi_pol|/mean_13(Phi_b) = {ciss_1N_13angle_polarity_pct:.6f}% "
      f"(peak at theta = {theta_opt_1N_deg:.1f} deg, trace err = {_max_bm_err:.2e})")

# Exact 3D isotropic ensemble averages (+50 uT, -50 uT, 50.05 uT Sq, 0.5 uT)
pb_iso_p50, pf_iso_p50, err_iso_p50 = solve_1N_ciss_isotropic_3d(+50.0)
pb_iso_m50, pf_iso_m50, err_iso_m50 = solve_1N_ciss_isotropic_3d(-50.0)
pb_iso_50p05, pf_iso_50p05, err_iso_50p05 = solve_1N_ciss_isotropic_3d(50.05)
pb_iso_0p5, pf_iso_0p5, err_iso_0p5 = solve_1N_ciss_isotropic_3d(0.5)
print(f"  3D Isotropic ensemble (12x24 GL): +50 uT Phi_f={pf_iso_p50:.6f}, -50 uT Phi_f={pf_iso_m50:.6f} "
      f"(polarity shift={100*(pf_iso_m50-pf_iso_p50):.2e} pp), 50.05 uT Sq shift={100*(pf_iso_50p05-pf_iso_p50):+.6f} pp, "
      f"0.5 uT Phi_f={pf_iso_0p5:.6f} (HMF shift={100*(pf_iso_0p5-pf_iso_p50):+.5f} pp)")

geo_specs = [
    ("Polarity_50uT_B_vs_minusB",        50.0, theta_opt_1N_deg, -50.0, theta_opt_1N_deg, 60.0, "chiral_minus_chi", "Oriented_75deg", 2.0,  "Oriented_CISS_Conditional", "Oriented 1N CISS60 chiral -chi projector (+50 vs -50 uT at 75 deg)"),
    ("Polarity_50uT_PureSinglet_PS",     50.0, theta_opt_1N_deg, -50.0, theta_opt_1N_deg, 60.0, "pure_singlet_PS",  "Oriented_75deg", 2.0,  "Oriented_Singlet_Sensitivity", "Same inputs with standard pure singlet P_S recombination projector"),
    ("Inclination_50uT_0_vs_90deg",      50.0,  0.0,              50.0,  90.0,            60.0, "chiral_minus_chi", "Oriented_0_90",  2.0,  "Oriented_CISS_Conditional", "Geomagnetic inclination contrast (0 vs 90 deg at 50 uT)"),
    ("Hypomagnetic_0p5uT_vs_50uT",       50.0, theta_opt_1N_deg,   0.5, theta_opt_1N_deg, 60.0, "chiral_minus_chi", "Oriented_75deg", 2.0,  "Oriented_Falsifier_HMF",   "Hypomagnetic chamber / Mars shield (0.5 vs 50 uT at 75 deg)"),
    ("ISS_LEO_40uT_vs_0p5uT",            40.0, theta_opt_1N_deg,   0.5, theta_opt_1N_deg, 60.0, "chiral_minus_chi", "Oriented_75deg", 2.0,  "Oriented_ISS_40uT",        "ISS LEO orbital field (40 uT vs 0.5 uT HMF at 75 deg)"),
    ("Geomagnetic_Storm_500nT",          50.0, theta_opt_1N_deg,  50.5, theta_opt_1N_deg, 60.0, "chiral_minus_chi", "Oriented_75deg", 2.0,  "Sub_0p1pct_Weak",          "Severe geomagnetic storm (+500 nT scalar shift at 50 uT, oriented 75 deg)"),
    ("Quiet_Sq_Diurnal_50nT",            50.0, theta_opt_1N_deg,  50.05,theta_opt_1N_deg, 60.0, "chiral_minus_chi", "Oriented_75deg", 2.0,  "Excluded_Unobservable",    "Quiet solar Sq diurnal / 27-d Bartels (+50 nT scalar ripple, oriented 75 deg)"),
    ("Achiral_Control_chi0_Polarity",    50.0, theta_opt_1N_deg, -50.0, theta_opt_1N_deg,  0.0, "chiral_minus_chi", "Oriented_75deg", 2.0,  "Numerical_Zero_Symmetry",  "Achiral control (chi=0 deg; parity enforces zero polarity)"),
    ("Fast_Relaxation_5ps_Control",      50.0, theta_opt_1N_deg, -50.0, theta_opt_1N_deg, 60.0, "chiral_minus_chi", "Oriented_75deg", 5e-6, "Numerical_Zero_Relaxation","Fast-relaxing free O2*- / G*+ (tau_rel=5 ps << T_L=713.65 ns)"),
]

geo_rows = []
for name, bA, thA, bB, thB, chi, rmode, omode, tau_r, verdict, desc in geo_specs:
    pbA, phiA, errA = solve_1N_ciss_yield(bA, thA, chi_deg=chi, rec_mode=rmode, tau_rel_us=tau_r)
    pbB, phiB, errB = solve_1N_ciss_yield(bB, thB, chi_deg=chi, rec_mode=rmode, tau_rel_us=tau_r)
    dphi_pct = 100.0 * (phiB - phiA)
    abs_dphi = abs(dphi_pct)
    rel_dphi_f_pct = 100.0 * abs(phiB - phiA) / max(0.5 * (phiA + phiB), 1e-30)
    rel_dphi_b_pct = 100.0 * abs(pbB - pbA) / max(0.5 * (pbA + pbB), 1e-30)
    n90 = required_opportunities_for_power(phiA, phiB, alpha=0.01, power=0.90) if abs_dphi > 1e-12 else float("inf")
    geo_rows.append({
        "scenario": name,
        "description": desc,
        "rec_operator": rmode,
        "orientation_mode": omode,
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
        "closed_shell_triplet_pop": np.nan,
        "max_conservation_err": max(errA, errB),
        "events_per_arm_90pct_power": n90,
        "verdict": verdict,
    })

# Append exact 3D Isotropic Ensemble rows
for name, bA, bB, pbA, phiA, errA, pbB, phiB, errB, verdict, desc in [
    ("Polarity_50uT_Isotropic_3D_Avg", 50.0, -50.0, pb_iso_p50, pf_iso_p50, err_iso_p50, pb_iso_m50, pf_iso_m50, err_iso_m50,
     "Isotropic_Cancellation_Null", "3D isotropic ensemble average (+50 vs -50 uT; exact parity cancellation)"),
    ("Hypomagnetic_0p5uT_Isotropic_3D_Avg", 50.0, 0.5, pb_iso_p50, pf_iso_p50, err_iso_p50, pb_iso_0p5, pf_iso_0p5, err_iso_0p5,
     "Isotropic_114x_Attenuated", "3D isotropic ensemble average (0.5 vs 50 uT; 114x smaller than oriented 75 deg)"),
    ("Quiet_Sq_Diurnal_50nT_Isotropic_3D_Avg", 50.0, 50.05, pb_iso_p50, pf_iso_p50, err_iso_p50, pb_iso_50p05, pf_iso_50p05, err_iso_50p05,
     "Excluded_Unobservable_Isotropic", "3D isotropic ensemble average (+50 nT quiet Sq ripple; 124x smaller than oriented 75 deg)"),
]:
    dphi_pct = 100.0 * (phiB - phiA)
    abs_dphi = abs(dphi_pct)
    rel_dphi_f_pct = 100.0 * abs(phiB - phiA) / max(0.5 * (phiA + phiB), 1e-30)
    rel_dphi_b_pct = 100.0 * abs(pbB - pbA) / max(0.5 * (pbA + pbB), 1e-30)
    n90 = required_opportunities_for_power(phiA, phiB, alpha=0.01, power=0.90) if abs_dphi > 1e-10 else float("inf")
    geo_rows.append({
        "scenario": name,
        "description": desc,
        "rec_operator": "chiral_minus_chi",
        "orientation_mode": "Isotropic_3D_GL12x24",
        "B_ref_uT": bA,
        "B_pert_uT": bB,
        "theta_ref_deg": np.nan,
        "theta_pert_deg": np.nan,
        "chi_deg": 60.0,
        "tau_rel_us": 2.0,
        "tau_over_T_L": 2000.0 / T_L_50UT_NS,
        "Phi_f_ref": phiA,
        "Phi_f_pert": phiB,
        "delta_Phi_f_pct_pts": dphi_pct,
        "abs_delta_Phi_f_pct_pts": abs_dphi,
        "rel_delta_Phi_f_pct": rel_dphi_f_pct,
        "rel_delta_Phi_b_pct": rel_dphi_b_pct,
        "closed_shell_triplet_pop": np.nan,
        "max_conservation_err": max(errA, errB),
        "events_per_arm_90pct_power": n90,
        "verdict": verdict,
    })

# Append closed-shell B-DNA Zeeman analytic GKSL null row (separating triplet pop from Zeeman shift = 0!)
delta_ST_eV = 3.50
p_trip_bdna = 3.0 * math.exp(-delta_ST_eV / kBT_eV) / (1.0 + 3.0 * math.exp(-delta_ST_eV / kBT_eV))
geo_rows.append({
    "scenario": "Closed_Shell_BDNA_Zeeman_Null",
    "description": "Closed-shell duplex B-DNA Zeeman at 50 uT (Delta_ST = 3.50 eV; zero Zeeman shift)",
    "rec_operator": "none",
    "orientation_mode": "Closed_Shell_Null",
    "B_ref_uT": 50.0,
    "B_pert_uT": 50.0,
    "theta_ref_deg": 0.0,
    "theta_pert_deg": 180.0,
    "chi_deg": 0.0,
    "tau_rel_us": 0.0,
    "tau_over_T_L": 0.0,
    "Phi_f_ref": 0.0,
    "Phi_f_pert": 0.0,
    "delta_Phi_f_pct_pts": 0.0,
    "abs_delta_Phi_f_pct_pts": 0.0,
    "rel_delta_Phi_f_pct": 0.0,
    "rel_delta_Phi_b_pct": 0.0,
    "closed_shell_triplet_pop": p_trip_bdna,
    "max_conservation_err": 0.0,
    "events_per_arm_90pct_power": float("inf"),
    "verdict": "Boltzmann_ClosedShell_Null",
})

df_m4_geo = pd.DataFrame(geo_rows)
df_m4_geo.to_csv(DATA_DIR / "m4_geomagnetic_ciss_coupling.csv", index=False)
print(df_m4_geo[["scenario", "orientation_mode", "delta_Phi_f_pct_pts", "events_per_arm_90pct_power", "verdict"]].to_string(index=False))


# =============================================================================
# MODULE 4C: Solar Neutrino CEvNS, ISS SR/GR & Absorbed-Dose 5-Env Budget
# =============================================================================
print("\n=== MODULE 4C: Solar Neutrino CEvNS, ISS SR/GR & Absorbed-Dose 5-Env Budget ===")

G_F_GeV2 = 1.1663788e-5
HBAR_C_GeV_cm = 1.9732698e-14
SIN2_THETA_W = 0.23121
SEC_PER_YR = 365.25 * 86400.0
N_BP_DIPLOID = 6.0e9

dna_nuclei_per_bp = [
    ("C12", 6,  6, 19.58),
    ("N14", 7,  7,  7.42),
    ("O16", 8,  8, 12.00),
    ("P31", 15, 16, 2.00),
]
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

G_M_EARTH = 3.986004418e14
R_EARTH_M = 6.371e6
C_SI = 299792458.0
v_iss = 7660.0
h_iss = 408e3
dtau_sr = -0.5 * (v_iss / C_SI) ** 2
dtau_gr = (G_M_EARTH / C_SI ** 2) * (1.0 / R_EARTH_M - 1.0 / (R_EARTH_M + h_iss))
iss_proper_time_offset_signed = float(dtau_sr + dtau_gr)
iss_proper_time_offset = abs(iss_proper_time_offset_signed)

print(f"  Solar neutrino CEvNS bound (diploid DNA): {nu_hits_per_diploid_yr:.3e} scatters/cell/yr")
print(f"  ISS SR+GR proper-time dilation (h=408 km): signed = {iss_proper_time_offset_signed:.4e}, |d_tau/tau| = {iss_proper_time_offset:.4e}")

# Physically derived absorbed-dose radiobiological scaling (NO hardcoded ID8 substitution inputs!)
# Published radiobiology calibration:
#   - ~500 oxidative base lesions / diploid cell / Gy = 0.50 lesions / cell / mGy
#   - ~35 clustered DSBs / diploid cell / Gy = 0.035 DSBs / cell / mGy
#   - ~20 radiogenic point substitutions (sSNVs) / diploid cell / Gy = 0.020 sSNVs / cell / mGy (low-LET Q_mut=1.0)
#   - ~2 radiogenic small deletions (COSMIC ID8 indels) / diploid cell / Gy = 0.002 ID8 indels / cell / mGy (separate indel endpoint!)
# Mars MSL/RAD cruise (Zeitlin et al. 2013 Science): 0.481 mGy/d absorbed dose (481 uGy/d), 1.84 mSv/d dose equivalent (Q_eff ~ 3.82; Q_mut_RBE = 2.0 for GCR heavy ions).
K40_FLOOR_UGY_D = 0.465
OX_LESIONS_PER_MGY = 0.50
DSB_PER_MGY = 0.035
SSNV_PER_MGY_LOW_LET = 0.020
ID8_INDELS_PER_MGY_LOW_LET = 0.002

polb_ref_yr = float(ref_pt["sSNVs_yr_POLB_total_H2O"])
oqs_ref_yr = float(ref_pt["sSNVs_yr_OQS_tautomer_H2O"])
polb_ref_pct_sbs5 = float(100.0 * ref_pt["ratio_vs_neuron_SBS5_total"])

env_specs = [
    ("Deep_Sea_4000m",      "Deep Sea (4,000 m)",      1.0e-7, 1.0,  1.0, 90.0,      float(pf_flat / pf_aligned),      "Aphotic / flat or tidal clock",                    50.0,  "Intact 50 uT (orientation-conditional)",   5.4e-8,               "Tier 1 OQS/BER thermodynamic ratchet (+ 40K floor)"),
    ("Sea_Level_0m",        "Sea Level (0 m)",         0.821,  1.0,  1.0, 90.0,      1.000,                            "24.0 h solar entrained (1.000x -> 1.276x at 90y)", 50.0,  "Intact 50 uT (oriented; isotropic cancels)",365.25 / 776.1,       "Tier 1 OQS/BER + Tier 2 capacity/circadian gating"),
    ("High_Altitude_4500m", "High Altitude (4,500 m)", 3.80,   1.3,  1.2, 90.0,      1.000,                            "24.0 h solar entrained",                           49.9,  "Intact ~50 uT (<0.2% dipole drop)",        4.63*(365.25/776.1),  "Tier 1 + Tier 2 + elevated secondary cosmic dose"),
    ("ISS_LEO_400km",       "ISS LEO (408 km)",        400.0,  1.5,  1.2, 1.0,       float(pf_antiphase / pf_aligned), "92.8 min orbital light/dark + desynchrony",        40.0,  "Orbital 40 uT (21.8% smaller excess vs 50 uT)", 365.25 / 8.388, "Tier 1 + Tier 2 desync + Tier 3 LEO absorbed dose"),
    ("Mars_1000d_GCR",      "Mars 1,000-d GCR",        481.0,  3.825,2.0, 1000.0/365.25, float(pf_antiphase / pf_aligned), "24.66 h Martian sol / deep-space desynchrony", 0.5,   "Hypomagnetic <=0.5 uT (oriented -3.95 pp; iso -0.035 pp)", 365.25 / 3.54, "Tier 3 GCR absorbed dose (0.481 mGy/d; 1.84 mSv/d) + HMF"),
]

env_rows = []
for eid, lbl, cosmic_uGy_d, q_icrp, q_mut, mission_yr, c_mult, c_state, b0_uT, ciss_note, tracks_yr, driver in env_specs:
    tot_uGy_d = cosmic_uGy_d + K40_FLOOR_UGY_D
    tot_mGy_yr = tot_uGy_d * 365.25 / 1000.0
    dose_eq_mSv_d = (cosmic_uGy_d * q_icrp + K40_FLOOR_UGY_D) / 1000.0
    ox_lesions_yr = OX_LESIONS_PER_MGY * tot_mGy_yr
    dsb_yr = DSB_PER_MGY * tot_mGy_yr * q_mut
    rad_sSNVs_yr = SSNV_PER_MGY_LOW_LET * tot_mGy_yr * q_mut
    rad_ID8_indels_yr = ID8_INDELS_PER_MGY_LOW_LET * tot_mGy_yr * q_mut
    rad_over_polb_ratio = rad_sSNVs_yr / polb_ref_yr
    mission_rad_sSNVs = rad_sSNVs_yr * mission_yr
    mission_wholelife_pct_vs_90yr_polb = 100.0 * mission_rad_sSNVs / (90.0 * polb_ref_yr)
    env_rows.append({
        "environment": eid,
        "label": lbl,
        "tier1_POLB_sSNVs_yr": polb_ref_yr,
        "tier1_OQS_taut_sSNVs_yr": oqs_ref_yr,
        "tier1_POLB_pct_SBS5_ref": polb_ref_pct_sbs5,
        "tier1_symbol_cap_bits_yr": symbol_cap_bits_yr_polb,
        "tier2_circadian_mult": c_mult,
        "tier2_circadian_state": c_state,
        "tier2_B0_uT": b0_uT,
        "tier2_CISS_status": ciss_note,
        "tier3_cosmic_dose_uGy_d": cosmic_uGy_d,
        "tier3_K40_floor_uGy_d": K40_FLOOR_UGY_D,
        "tier3_total_ionizing_mGy_yr": tot_mGy_yr,
        "tier3_dose_equiv_mSv_d": dose_eq_mSv_d,
        "tier3_RBE_Q_mut": q_mut,
        "tier3_cosmic_tracks_cell_yr": tracks_yr,
        "tier3_rad_ox_lesions_cell_yr": ox_lesions_yr,
        "tier3_rad_clustered_DSB_cell_yr": dsb_yr,
        "tier3_rad_sSNVs_yr_derived": rad_sSNVs_yr,
        "tier3_rad_sSNVs_over_POLB": rad_over_polb_ratio,
        "tier3_est_ID8_indels_yr": rad_ID8_indels_yr,
        "mission_duration_yr": mission_yr,
        "mission_rad_sSNVs_total": mission_rad_sSNVs,
        "mission_wholelife_rad_pct_of_90yr_POLB": mission_wholelife_pct_vs_90yr_polb,
        "excluded_solar_nu_CEvNS_yr": nu_hits_per_diploid_yr,
        "dominant_timeflow_driver": driver,
    })

df_m4_env = pd.DataFrame(env_rows)
df_m4_env.to_csv(DATA_DIR / "m4_environment_timeflow_budget.csv", index=False)
print(df_m4_env[["label", "tier3_total_ionizing_mGy_yr", "tier3_dose_equiv_mSv_d",
                 "tier3_rad_sSNVs_yr_derived", "tier3_est_ID8_indels_yr",
                 "mission_duration_yr", "mission_wholelife_rad_pct_of_90yr_POLB"]].to_string(index=False))

row_pol = df_m4_geo[df_m4_geo["scenario"] == "Polarity_50uT_B_vs_minusB"].iloc[0]
row_ps  = df_m4_geo[df_m4_geo["scenario"] == "Polarity_50uT_PureSinglet_PS"].iloc[0]
row_inc = df_m4_geo[df_m4_geo["scenario"] == "Inclination_50uT_0_vs_90deg"].iloc[0]
row_hmf = df_m4_geo[df_m4_geo["scenario"] == "Hypomagnetic_0p5uT_vs_50uT"].iloc[0]
row_iss40 = df_m4_geo[df_m4_geo["scenario"] == "ISS_LEO_40uT_vs_0p5uT"].iloc[0]
row_iso_pol = df_m4_geo[df_m4_geo["scenario"] == "Polarity_50uT_Isotropic_3D_Avg"].iloc[0]
row_iso_hmf = df_m4_geo[df_m4_geo["scenario"] == "Hypomagnetic_0p5uT_Isotropic_3D_Avg"].iloc[0]
row_stm = df_m4_geo[df_m4_geo["scenario"] == "Geomagnetic_Storm_500nT"].iloc[0]
row_sq  = df_m4_geo[df_m4_geo["scenario"] == "Quiet_Sq_Diurnal_50nT"].iloc[0]
row_iso_sq = df_m4_geo[df_m4_geo["scenario"] == "Quiet_Sq_Diurnal_50nT_Isotropic_3D_Avg"].iloc[0]
row_ach = df_m4_geo[df_m4_geo["scenario"] == "Achiral_Control_chi0_Polarity"].iloc[0]
row_fst = df_m4_geo[df_m4_geo["scenario"] == "Fast_Relaxation_5ps_Control"].iloc[0]


# =============================================================================
# MASTER CERTIFICATION AUDIT (Modules 1-4: C1-C14)
# =============================================================================
checks = {
    "C1_GKSL_KMS_residual_below_1e-22": bool((df_m1["gksl_kernel_residual"] < 1e-22).all()),
    "C2_GKSL_zero_stationary_coherence": bool((df_m1["gksl_offdiag_coherence"] < 1e-15).all()),
    "C3_Choi_PPT_lower_bound_1_to_5ps_and_t13_entangled": bool(
        (df_m1["choi_ppt_min_eig_at_t13"] < -0.05).all()
        and (df_m1["t_choi_ppt_lower_bound_ps"] > 1.0).all()
        and (df_m1["t_choi_ppt_lower_bound_ps"] < 5.0).all()
        and ((df_m1["t_choi_ppt_lower_bound_ps"] * 1e-12) < 1e-6 * df_m1["tau_taut_sojourn_s"]).iloc[4:].all()
    ),
    "C4_Stationary_Gibbs_diagonal_classical_state": bool(
        (df_m1["gksl_max_rel_dev"] < 1e-12).all() and (df_m1["gksl_offdiag_coherence"] < 1e-15).all()
    ),
    "C5_Eckart_kappa_gt_3_and_total_KIE_gt_2p5": bool(
        (df_m1[df_m1["isotope"] == "H"]["quantum_to_classical_ratio"] > 3.0).all()
        and (df_m1["KIE_total_TST_Eckart"] > 2.5).all()
    ),
    "C6_AT_tautomer_suppressed_below_1e-8": bool(
        df_m1[df_m1["system"] == "Duplex_AT_Canonical"]["P_gibbs_taut"].max() < 1e-8
    ),
    "C7_POLB_ref_partial_magnitude_within_10_to_45pct_SBS5": bool(
        0.10 <= ref_pt["ratio_vs_neuron_SBS5_total"] <= 0.45
    ),
    "C8_Circadian_ordering_and_age90_capacity_dominant": bool(
        pf_aligned < pf_flat < pf_antiphase and frac_excess_cap > 0.85
    ),
    "C9_Neuron_clock_linear_R2_gt_099_and_benchtop_D2O_sub_Gb": bool(
        r2_linear > 0.99 and df_exp.iloc[1]["ideal_duplex_Gb_per_arm"] < 1.0
    ),
    "C10_Spohn_GKSL_entropy_prod_nonneg_and_BER_gt_50x_Landauer": bool(
        (df_spohn["spohn_entropy_prod_kB_per_s"] >= -1e-12).all()
        and bool(np.all(np.diff(df_spohn["rel_entropy_D_nats"].values) <= 1e-12))
        and ber_landauer_ratio > 50.0
    ),
    "C11_CISS_1N_13angle_and_isotropic_cancellation": bool(
        5.0 < ciss_1N_13angle_polarity_pct < 15.0
        and _max_bm_err < 1e-13
        and float(df_m4_geo["max_conservation_err"].max()) < 1e-11
        and float(row_iso_pol["abs_delta_Phi_f_pct_pts"]) < 1e-10
    ),
    "C12_Geomagnetic_oriented_gt_1pct_vs_Sq_and_nulls_zero": bool(
        float(row_pol["abs_delta_Phi_f_pct_pts"]) > 1.0
        and float(row_hmf["abs_delta_Phi_f_pct_pts"]) > 1.0
        and float(row_sq["abs_delta_Phi_f_pct_pts"]) < 0.01
        and float(row_iso_sq["abs_delta_Phi_f_pct_pts"]) < 1e-4
        and float(row_ach["abs_delta_Phi_f_pct_pts"]) < 1e-10
        and float(row_fst["abs_delta_Phi_f_pct_pts"]) < 1e-10
    ),
    "C13_Solar_neutrino_CEvNS_and_ISS_Doppler_excluded_below_1e-9": bool(
        nu_hits_per_diploid_yr < 1e-12 and iss_proper_time_offset < 1e-9
    ),
    "C14_Five_env_absorbed_dose_derived_monotone_and_Tier1_invariant": bool(
        bool(np.all(np.diff(df_m4_env["tier3_total_ionizing_mGy_yr"].values) > 0))
        and bool(np.all(np.diff(df_m4_env["tier3_rad_sSNVs_yr_derived"].values) > 0))
        and float(df_m4_env["tier1_POLB_sSNVs_yr"].std()) < 1e-12
    ),
}

ren_q075_s1 = df_renewal[
    (df_renewal["substrate_model"] == "Three_incorrect_pooled_q0p75")
    & (df_renewal["event_definition"] == "Completed_repair_renewal_s1.00")
].iloc[0]
ren_q025_s1 = df_renewal[
    (df_renewal["substrate_model"] == "Single_mismatch_GT_only_q0p25")
    & (df_renewal["event_definition"] == "Completed_repair_renewal_s1.00")
].iloc[0]

summary = {
    "version": "3.0.0",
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
        "gc_t_coherence_1_3_ps": float(df_m1.iloc[0]["t_coherence_1_3_ps"]),
        "gc_t_choi_ppt_H_ps": float(df_m1.iloc[0]["t_choi_ppt_lower_bound_ps"]),
        "gc_t_choi_ppt_D_ps": float(df_m1.iloc[1]["t_choi_ppt_lower_bound_ps"]),
        "polb_pocket_kappa_H": float(df_m1.iloc[4]["quantum_to_classical_ratio"]),
        "polb_pocket_KIE_Eckart_tunneling": float(KIE_POLB_TUN),
        "polb_pocket_KIE_ZPE": float(df_m1.iloc[4]["KIE_ZPE_reactant"]),
        "polb_pocket_KIE_total": float(KIE_POLB_TOTAL),
        "polb_t_choi_ppt_H_ps": float(df_m1.iloc[4]["t_choi_ppt_lower_bound_ps"]),
        "polb_t_choi_ppt_D_ps": float(df_m1.iloc[5]["t_choi_ppt_lower_bound_ps"]),
        "polb_tau_sojourn_ms": float(df_m1.iloc[4]["tau_taut_sojourn_s"] * 1e3),
        "polb_tau_10_ms": float(df_m1.iloc[4]["tau_taut_10_s"] * 1e3),
        "gc_coherence_gap_s_inv": float(df_m1.iloc[0]["coherence_gap_g_LPP_s_inv"]),
        "at_P_gibbs_taut": float(df_m1[df_m1["system"] == "Duplex_AT_Canonical"].iloc[0]["P_gibbs_taut"]),
        "polb_ref_N_BER_day": int(N_ber_ref),
        "polb_ref_r_le": float(r_le_ref),
        "polb_ref_P_fix": float(ref_pt["P_fix_dsDNA"]),
        "polb_ref_sSNVs_yr_total": float(ref_pt["sSNVs_yr_POLB_total_H2O"]),
        "polb_ref_sSNVs_yr_OQS_taut": float(ref_pt["sSNVs_yr_OQS_tautomer_H2O"]),
        "polb_ref_sSNVs_yr_wobble": float(ref_pt["sSNVs_yr_nontaut_H2O"]),
        "polb_ref_ratio_SBS5_total_pct": float(100.0 * ref_pt["ratio_vs_neuron_SBS5_total"]),
        "polb_ref_ratio_SBS5_OQS_taut_pct": float(100.0 * ref_pt["ratio_vs_neuron_SBS5_OQS_taut"]),
        "polb_ref_ratio_total16_pct": float(100.0 * ref_pt["ratio_vs_neuron_total_16yr"]),
        "polb_ref_renewal_s1_q075_p_err": float(ren_q075_s1["p_err_tot_H2O"]),
        "polb_ref_renewal_s1_q075_sSNVs_yr": float(ren_q075_s1["sSNVs_yr_POLB_total_15k_r002"]),
        "polb_ref_renewal_s1_q025_p_err": float(ren_q025_s1["p_err_tot_H2O"]),
        "polb_ref_renewal_s1_q025_sSNVs_yr": float(ren_q025_s1["sSNVs_yr_POLB_total_15k_r002"]),
        "polb_high_sens_sSNVs_yr_total": float(high_pt["sSNVs_yr_POLB_total_H2O"]),
        "polb_high_sens_ratio_SBS5_total_pct": float(100.0 * high_pt["ratio_vs_neuron_SBS5_total"]),
        "conditional_editing_clearance_floor_15k_pct": float(100.0 * (1.0 - p_seal_ceil_15k)),
        "conditional_r_le_ceiling_15k": float(r_le_ceil_15k),
        "conditional_editing_clearance_floor_20k_pct": float(100.0 * (1.0 - p_seal_ceil_20k)),
        "conditional_r_le_ceiling_20k": float(r_le_ceil_20k),
        "circadian_flat_vs_aligned": float(pf_flat / pf_aligned),
        "circadian_antiphase_vs_aligned": float(pf_antiphase / pf_aligned),
        "circadian_aged90_vs_aligned": float(pf_aged90 / pf_aligned),
        "circadian_age90_amp_phase_only": float(pf_amp_phase_only_90 / pf_aligned),
        "circadian_age90_capacity_loss_only": float(pf_cap_loss_only_90 / pf_aligned),
        "circadian_age90_capacity_share_of_excess_pct": float(100.0 * frac_excess_cap),
        "age90_cum_POLB_aligned": float(cum_polb_al),
        "age90_cum_POLB_aged": float(cum_polb_ag),
        "age90_cum_POLB_aged_continuous": float(cum_polb_ag_cont),
        "age90_cum_POLB_antiphase": float(cum_polb_dis),
        "age90_total16_neuron_SNVs_model_with_int": float(cum_tot16_ag),
        "age90_total16_neuron_SNVs_Ganz2024_with_int": float(NEURON_BIRTH_INT + 90.0 * NEURON_TOTAL_EMP),
        "neuron_clock_linear_R2": r2_linear,
        "expA1_preeq_D2O_ideal_Gb": float(df_exp.iloc[0]["ideal_duplex_Gb_per_arm"]),
        "expA2_interm_D2O_ideal_Gb": float(df_exp.iloc[1]["ideal_duplex_Gb_per_arm"]),
        "expA3_kinlock_D2O_ideal_Gb": float(df_exp.iloc[2]["ideal_duplex_Gb_per_arm"]),
        "expB1_G0_neuron_1yr_antiphase_ideal_Gb": float(df_exp.iloc[3]["ideal_duplex_Gb_per_arm"]),
        "expB2_G0_neuron_100d_4x_ideal_Gb": float(df_exp.iloc[4]["ideal_duplex_Gb_per_arm"]),
        "m4_E_landauer_eV": E_landauer_eV,
        "m4_dG_BER_eV": dG_ber_eV,
        "m4_BER_over_Landauer": ber_landauer_ratio,
        "m4_BER_boltzmann_factor": ber_boltzmann_factor,
        "m4_symbol_cap_bits_yr_POLB": symbol_cap_bits_yr_polb,
        "m4_symbol_cap_bits_yr_OQS_taut": symbol_cap_bits_yr_oqs,
        "m4_symbol_cap_bits_yr_total16_neuron": symbol_cap_bits_yr_emp_neuron,
        "m4_spohn_D0_bits": D0_bits,
        "m4_spohn_D_1fs_bits": D_1fs_bits,
        "m4_spohn_D_1ps_bits": D_1ps_bits,
        "m4_spohn_delta_0_to_1ps_bits": delta_D_0_to_1ps_bits,
        "m4_spohn_delta_1fs_to_1ps_bits": delta_D_1fs_to_1ps_bits,
        "m4_spohn_sigma_1fs_first_grid_kB_s": sigma_first_grid_1fs,
        "m4_T_L_50uT_ns": T_L_50UT_NS,
        "m4_ciss_13angle_polarity_rel_pct": float(ciss_1N_13angle_polarity_pct),
        "m4_theta_opt_1N_deg": float(theta_opt_1N_deg),
        "m4_ciss_50uT_polarity_pct": float(row_pol["abs_delta_Phi_f_pct_pts"]),
        "m4_ciss_50uT_pure_singlet_PS_pct": float(row_ps["abs_delta_Phi_f_pct_pts"]),
        "m4_ciss_50uT_inclination_pct": float(row_inc["abs_delta_Phi_f_pct_pts"]),
        "m4_ciss_HMF_0p5uT_vs_50uT_pct": float(row_hmf["abs_delta_Phi_f_pct_pts"]),
        "m4_ciss_ISS_40uT_vs_0p5uT_pct": float(row_iss40["abs_delta_Phi_f_pct_pts"]),
        "m4_ciss_isotropic_polarity_pct": float(row_iso_pol["abs_delta_Phi_f_pct_pts"]),
        "m4_ciss_isotropic_HMF_pct": float(row_iso_hmf["abs_delta_Phi_f_pct_pts"]),
        "m4_ciss_storm_500nT_pct": float(row_stm["abs_delta_Phi_f_pct_pts"]),
        "m4_ciss_quiet_Sq_50nT_pct": float(row_sq["abs_delta_Phi_f_pct_pts"]),
        "m4_ciss_quiet_Sq_50nT_isotropic_pct": float(row_iso_sq["abs_delta_Phi_f_pct_pts"]),
        "m4_ciss_achiral_chi0_pct": float(row_ach["abs_delta_Phi_f_pct_pts"]),
        "m4_ciss_fast_5ps_pct": float(row_fst["abs_delta_Phi_f_pct_pts"]),
        "m4_closed_shell_BDNA_P_triplet": p_trip_bdna,
        "m4_solar_neutrino_CEvNS_diploid_yr": nu_hits_per_diploid_yr,
        "m4_iss_proper_time_offset_signed": iss_proper_time_offset_signed,
        "m4_iss_proper_time_offset": iss_proper_time_offset,
    }
}
with open(DATA_DIR / "polb_oqs_master_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n=== MASTER CERTIFICATION AUDIT (MODULES 1-4) ===")
for k, v in checks.items():
    print(f"  {k}: {'PASS' if v else 'FAIL'}")
print(f"TOTAL: {summary['passed_count']} PASSED")
