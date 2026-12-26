#!/usr/bin/env python3
"""
Module 5: Sequence-Resolved Open-Quantum DNA Circuits, External-Signal
Include/Exclude Ablation (S0-S7), Real vs. Fake Controls, Non-Local
Circuit-Breaker Rewiring, and Empirical E. coli REL606 LTEE Validation.

Deterministic seed: SEED = 20261225
Author: Nahuel Aquiles Garcia
"""

import collections
import gzip
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.stats import mannwhitneyu

SEED = 20261225
RNG = np.random.default_rng(SEED)

# Physical constants (exact SI / CODATA)
HBAR_EV_S = 6.582119569e-16
KB_EV_K = 8.617333262e-5
T_K = 310.15
KBT_EV = KB_EV_K * T_K  # 0.02672666 eV
LN2 = math.log(2.0)

# Portable relative paths (overridable via POLB_OUT_DIR for clean-room testing)
REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(os.environ.get("POLB_OUT_DIR", str(REPO_ROOT))).resolve()
DATA_DIR = OUT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
INPUTS_DIR = REPO_ROOT / "inputs"
LTEE_DIR = INPUTS_DIR / "ltee"


def _read_text_maybe_gz(path: Path) -> str:
    """Read UTF-8 text from plain or gzipped reference input."""
    if path.exists():
        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                return fh.read()
        return path.read_text(encoding="utf-8")
    gz_path = Path(f"{path}.gz")
    if gz_path.exists():
        with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
            return fh.read()
    raise FileNotFoundError(f"Required reference input not found: {path} (or {gz_path})")


# ---------------------------------------------------------------------------
# 1. Sequence Utilities & Matched Fake-Control Generators
# ---------------------------------------------------------------------------

def revcomp(seq: str) -> str:
    return seq.translate(str.maketrans("ACGTacgt", "TGCAtgca"))[::-1]


def find_g4_mask(seq: str) -> np.ndarray:
    """Identify canonical intramolecular G4 spans on either strand (G3+N1-7G3+N1-7G3+N1-7G3+)."""
    L = len(seq)
    mask = np.zeros(L, dtype=bool)
    pat_g = re.compile(r"G{3,}[ACGT]{1,7}G{3,}[ACGT]{1,7}G{3,}[ACGT]{1,7}G{3,}")
    pat_c = re.compile(r"C{3,}[ACGT]{1,7}C{3,}[ACGT]{1,7}C{3,}[ACGT]{1,7}C{3,}")
    for m in pat_g.finditer(seq):
        for i in range(m.start(), m.end()):
            if seq[i] == "G":
                mask[i] = True
    for m in pat_c.finditer(seq):
        for i in range(m.start(), m.end()):
            if seq[i] == "C":
                mask[i] = True
    return mask


def dinucleotide_shuffle(seq: str, rng: np.random.Generator) -> str:
    """
    Exact Altschul-Erickson Eulerian dinucleotide-preserving shuffle.
    Preserves exact mononucleotide counts, exact dinucleotide counts, and first/last base.
    """
    if len(seq) <= 2:
        return seq
    bases = list("ACGT")
    # Build directed multigraph edges
    adj = {b: [] for b in bases}
    for i in range(len(seq) - 1):
        adj[seq[i]].append(seq[i + 1])
    last_base = seq[-1]
    present = [b for b in bases if adj[b] or b == last_base]

    # Sample random spanning arborescence rooted at last_base (last-edge rule)
    for _attempt in range(500):
        last_edge = {}
        ok = True
        for b in present:
            if b == last_base:
                continue
            if not adj[b]:
                ok = False
                break
            last_edge[b] = adj[b][int(rng.integers(0, len(adj[b])))]
        if not ok:
            continue
        # Verify every present node != last_base reaches last_base via last_edge (acyclic tree)
        acyclic = True
        for b in present:
            if b == last_base:
                continue
            cur = b
            seen = {cur}
            while cur != last_base:
                nxt = last_edge.get(cur)
                if nxt is None or nxt in seen:
                    acyclic = False
                    break
                seen.add(nxt)
                cur = nxt
            if not acyclic:
                break
        if not acyclic:
            continue

        # Build shuffled edge lists with last_edge placed at the end of each vertex's list
        edge_lists = {}
        for b in present:
            lst = list(adj[b])
            if b != last_base:
                le = last_edge[b]
                lst.remove(le)
                rng.shuffle(lst)
                lst.append(le)
            else:
                rng.shuffle(lst)
            edge_lists[b] = lst

        out = [seq[0]]
        cur = seq[0]
        idx = {b: 0 for b in present}
        while idx[cur] < len(edge_lists[cur]):
            nxt = edge_lists[cur][idx[cur]]
            idx[cur] += 1
            out.append(nxt)
            cur = nxt
        if len(out) == len(seq):
            return "".join(out)

    # Fallback: preserve GC via Fisher-Yates (should practically never trigger)
    arr = list(seq)
    rng.shuffle(arr)
    return "".join(arr)


def mononucleotide_shuffle(seq: str, rng: np.random.Generator) -> str:
    arr = list(seq)
    rng.shuffle(arr)
    return "".join(arr)


def strand_balanced_gc_fake(seq: str, rng: np.random.Generator) -> str:
    """
    Generate a matched-GC fake duplex control preserving exact G+C count and A+T count
    but assigning G/C and A/T symmetrically across strands (standard Watson-Crick parity
    without promoter homopurine strand bias).
    """
    n_gc = sum(1 for b in seq if b in ("G", "C"))
    n_at = len(seq) - n_gc
    n_g = n_gc // 2
    n_c = n_gc - n_g
    n_a = n_at // 2
    n_t = n_at - n_a
    arr = ["G"] * n_g + ["C"] * n_c + ["A"] * n_a + ["T"] * n_t
    rng.shuffle(arr)
    return "".join(arr)


def gini_coefficient(x: np.ndarray) -> float:
    arr = np.sort(np.asarray(x, dtype=float))
    n = len(arr)
    s = np.sum(arr)
    if s <= 0 or n == 0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=float)
    return float(np.sum((2.0 * idx - n - 1.0) * arr) / (n * s))


# ---------------------------------------------------------------------------
# 2. Exact Tight-Binding Open-Quantum GKSL pi-Stack Charge-Transport Engine
# ---------------------------------------------------------------------------

def build_duplex_tb_params(
    seq: str,
    mismatch_pos: int | None = None,
    uncoupled_null: bool = False,
):
    """
    Strand-symmetric duplex purine-carrier tight-binding Hamiltonian parameters.
    Grounded in published nucleobase ionization potentials & pi-stack couplings
    (Bixon et al. 1999; Giese 2002; Voityuk 2000; Lee et al. 2010; Mantela et al. 2023).
    """
    seq = seq.upper()
    L = len(seq)
    # Purine carrier at each bp: G/C -> 'G', A/T -> 'A'; strand +1 for G/A, -1 for C/T
    purine = np.array(["G" if b in ("G", "C") else "A" for b in seq])
    strand = np.array([1 if b in ("G", "A") else -1 for b in seq], dtype=int)
    g4_mask = find_g4_mask(seq)

    # On-site hole energies eps_i (eV relative to isolated G = 0.00 eV)
    eps = np.where(purine == "G", 0.0, 0.49)

    # Intra-strand 5'-GG-3' and 5'-GGG-3' stacking stabilization (strand-symmetric!)
    # + strand: 5' is lower index -> i in GG gets -0.22 eV; in GGG: i gets -0.28, i+1 gets -0.34
    for i in range(L - 1):
        if seq[i] == "G" and seq[i + 1] == "G":
            eps[i] = min(eps[i], -0.22)
    for i in range(L - 2):
        if seq[i : i + 3] == "GGG":
            eps[i] = min(eps[i], -0.28)
            eps[i + 1] = min(eps[i + 1], -0.34)
    # - strand (C on + strand; 5' of - strand is higher index)
    for i in range(L - 1):
        if seq[i] == "C" and seq[i + 1] == "C":
            eps[i + 1] = min(eps[i + 1], -0.22)
    for i in range(L - 2):
        if seq[i : i + 3] == "CCC":
            eps[i + 2] = min(eps[i + 2], -0.28)
            eps[i + 1] = min(eps[i + 1], -0.34)

    # Canonical G-quadruplex tetrad stacking stabilization (-0.08 eV)
    eps[g4_mask] -= 0.08

    # Nearest-neighbor pi-stack electronic couplings t_{i, i+1} (eV)
    t_nn = np.zeros(L - 1, dtype=float)
    if not uncoupled_null:
        for i in range(L - 1):
            same_strand = strand[i] == strand[i + 1]
            p1, p2 = purine[i], purine[i + 1]
            if same_strand:
                if p1 == "G" and p2 == "G":
                    t_nn[i] = 0.085
                elif p1 == "A" and p2 == "A":
                    t_nn[i] = 0.045
                else:
                    t_nn[i] = 0.055
            else:
                if p1 == "G" and p2 == "G":
                    t_nn[i] = 0.020
                elif p1 == "A" and p2 == "A":
                    t_nn[i] = 0.012
                else:
                    t_nn[i] = 0.015

    # Optional wobble mismatch / structural lesion circuit-breaker (Lee et al. 2010)
    if mismatch_pos is not None and 0 <= mismatch_pos < L:
        eps[mismatch_pos] += 0.30
        if mismatch_pos > 0:
            t_nn[mismatch_pos - 1] *= 0.10
        if mismatch_pos < L - 1:
            t_nn[mismatch_pos] *= 0.10

    # Irreversible water-trapping rates k_trap (s^-1): G*+ + H2O -> 8-oxoG (~1e7 s^-1)
    # Deeper traps (GG/GGG/G4) have higher chemical capture propensity; A:T minimal background
    k_trap = np.where(purine == "G", 1.0e7, 1.0e3)
    k_trap[eps <= -0.20] = 2.0e7
    k_trap[eps <= -0.30] = 3.5e7
    k_trap[g4_mask] = 5.0e7

    return eps, t_nn, k_trap, purine, g4_mask


def solve_gksl_hole_transport(
    seq: str,
    rho0_diag: np.ndarray | None = None,
    mismatch_pos: int | None = None,
    uncoupled_null: bool = False,
    gamma_phi: float = 1.0e13,
    k_hop_ref: float = 5.0e10,
    band_width: int | None = None,
    check_psd: bool = False,
):
    """
    Solve the exact Laplace-integrated L-site open-quantum GKSL master equation:
        L(R) = -rho(0),   where R = int_0^inf rho(t) dt,
        L(R) = -(i/hbar)[H_CT, R] + L_deph(R) + L_KMS_hop(R) - 0.5 {K_trap, R}.

    Exact site-resolved trapping probability:
        P_trap(i) = k_trap[i] * R[i, i],   sum_i P_trap(i) = 1 identically.

    When band_width is None, solves the FULL L^2 x L^2 Lindblad superoperator.
    When band_width = B, retains exact coherent off-diagonals |i - j| <= B.
    """
    L = len(seq)
    eps, t_nn, k_trap, purine, g4_mask = build_duplex_tb_params(
        seq, mismatch_pos=mismatch_pos, uncoupled_null=uncoupled_null
    )
    if rho0_diag is None:
        rho0_diag = np.full(L, 1.0 / L, dtype=float)
    else:
        rho0_diag = np.asarray(rho0_diag, dtype=float)
        rho0_diag = rho0_diag / np.sum(rho0_diag)

    # KMS phonon-assisted nearest-neighbor hopping rates (exact detailed balance)
    k_fwd = np.zeros(L - 1, dtype=float)  # i -> i+1
    k_bwd = np.zeros(L - 1, dtype=float)  # i+1 -> i
    t_ref = 0.085
    for i in range(L - 1):
        if t_nn[i] > 0.0:
            pref = k_hop_ref * (t_nn[i] / t_ref) ** 2
            dE = eps[i + 1] - eps[i]
            k_fwd[i] = pref * math.exp(-max(0.0, dE) / KBT_EV)
            k_bwd[i] = pref * math.exp(-max(0.0, -dE) / KBT_EV)

    # Total out-hopping rate per site
    k_out = np.zeros(L, dtype=float)
    k_out[:-1] += k_fwd
    k_out[1:] += k_bwd

    # Active index pairs (i, j)
    B = L if band_width is None else band_width
    pairs = []
    idx_map = {}
    for i in range(L):
        j_lo = max(0, i - B)
        j_hi = min(L, i + B + 1)
        for j in range(j_lo, j_hi):
            idx_map[(i, j)] = len(pairs)
            pairs.append((i, j))
    N_var = len(pairs)

    rows = []
    cols = []
    vals = []

    def add_entry(r, c, v):
        if v != 0.0:
            rows.append(r)
            cols.append(c)
            vals.append(v)

    omega_eps = eps / HBAR_EV_S
    omega_t = t_nn / HBAR_EV_S

    for idx, (i, j) in enumerate(pairs):
        if i == j:
            # Diagonal population equation:
            # dR_ii/dt = -(k_trap[i] + k_out[i]) R_ii + sum_nbr k_{nbr->i} R_{nbr,nbr}
            #            - i * sum_nbr omega_t (R_{nbr,i} - R_{i,nbr})
            add_entry(idx, idx, -(k_trap[i] + k_out[i]))
            if i > 0:
                add_entry(idx, idx_map[(i - 1, i - 1)], k_fwd[i - 1])
                if (i - 1, i) in idx_map:
                    add_entry(idx, idx_map[(i - 1, i)], -1j * omega_t[i - 1])
                    add_entry(idx, idx_map[(i, i - 1)], 1j * omega_t[i - 1])
            if i < L - 1:
                add_entry(idx, idx_map[(i + 1, i + 1)], k_bwd[i])
                if (i + 1, i) in idx_map:
                    add_entry(idx, idx_map[(i + 1, i)], -1j * omega_t[i])
                    add_entry(idx, idx_map[(i, i + 1)], 1j * omega_t[i])
        else:
            # Off-diagonal coherence equation (i != j):
            # Decay rate = gamma_phi + 0.5*(k_trap[i]+k_trap[j]+k_out[i]+k_out[j])
            diag_val = -1j * (omega_eps[i] - omega_eps[j]) - (
                gamma_phi + 0.5 * (k_trap[i] + k_trap[j] + k_out[i] + k_out[j])
            )
            add_entry(idx, idx, diag_val)
            # Hamiltonian commutator: -i * (H R - R H)_{ij}
            if i > 0 and (i - 1, j) in idx_map:
                add_entry(idx, idx_map[(i - 1, j)], -1j * omega_t[i - 1])
            if i < L - 1 and (i + 1, j) in idx_map:
                add_entry(idx, idx_map[(i + 1, j)], -1j * omega_t[i])
            if j > 0 and (i, j - 1) in idx_map:
                add_entry(idx, idx_map[(i, j - 1)], 1j * omega_t[j - 1])
            if j < L - 1 and (i, j + 1) in idx_map:
                add_entry(idx, idx_map[(i, j + 1)], 1j * omega_t[j])

    A = sparse.csc_matrix((vals, (rows, cols)), shape=(N_var, N_var), dtype=np.complex128)
    rhs = np.zeros(N_var, dtype=np.complex128)
    for i in range(L):
        rhs[idx_map[(i, i)]] = -rho0_diag[i]

    lu = sparse.linalg.splu(A)
    sol = lu.solve(rhs)
    for _ in range(2):
        res_vec = rhs - A.dot(sol)
        sol = sol + lu.solve(res_vec)

    R_diag = np.array([sol[idx_map[(i, i)]].real for i in range(L)], dtype=float)
    P_trap = k_trap * R_diag
    prob_sum_err = abs(float(np.sum(P_trap)) - 1.0)
    mean_residence_ns = float(np.sum(R_diag)) * 1e9

    min_eig = np.nan
    herm_err = np.nan
    if check_psd:
        R_mat = np.zeros((L, L), dtype=np.complex128)
        for idx, (i, j) in enumerate(pairs):
            R_mat[i, j] = sol[idx]
        herm_err = float(np.max(np.abs(R_mat - R_mat.conj().T)))
        # Normalize R_mat by its trace so eigenvalue threshold is dimensionless
        R_norm = 0.5 * (R_mat + R_mat.conj().T) / max(1e-30, float(np.trace(R_mat).real))
        min_eig = float(np.min(np.linalg.eigvalsh(R_norm)))

    return {
        "P_trap": P_trap,
        "eps": eps,
        "t_nn": t_nn,
        "k_trap": k_trap,
        "purine": purine,
        "g4_mask": g4_mask,
        "prob_sum_err": prob_sum_err,
        "min_eig_norm": min_eig,
        "herm_err": herm_err,
        "mean_residence_ns": mean_residence_ns,
    }


# ---------------------------------------------------------------------------
# 3. Sequence-Resolved Mutation Accumulation & S0-S7 External-Signal Ablation
# ---------------------------------------------------------------------------

def load_certified_tier123_params():
    """Load exact certified parameters from Modules 1-4 on disk (zero hardcoding)."""
    ms = json.loads((DATA_DIR / "polb_oqs_master_summary.json").read_text())["headline_metrics"]
    ciss_df = pd.read_csv(DATA_DIR / "m4_geomagnetic_ciss_coupling.csv").set_index("scenario")
    env_df = pd.read_csv(DATA_DIR / "m4_environment_timeflow_budget.csv").set_index("environment")
    m1_df = pd.read_csv(DATA_DIR / "m1_oqs_gksl_audit.csv")
    return ms, ciss_df, env_df, m1_df


def compute_sequence_mutation_profile(
    seq: str,
    gksl_res: dict,
    ms: dict,
    ciss_df: pd.DataFrame,
    env_df: pd.DataFrame,
    circadian_mode: str = "flat",        # "flat", "aligned", "antiphase", "aged_0_90"
    magnetic_mode: str = "off",          # "off", "earth_50uT", "polarity_minus50uT", "hmf_0p5uT", "sq_50nT"
    cosmic_env: str = "none",            # "none", "Deep_Sea_4000m", "Sea_Level_0m", "High_Altitude_4500m", "ISS_LEO_400km", "Mars_1000d_GCR"
    include_excluded_nulls: bool = False,
    years: float = 90.0,
    cohort_cells: float = 1.0e6,         # 10^6 post-mitotic neurons (duplex/NanoSeq cohort scale)
):
    """
    Compute site-resolved mutation accumulation across a 60 bp human genomic locus over
    `years` (default 90 yr) across `cohort_cells` post-mitotic neurons, toggling each
    external physical signal ON or OFF explicitly.

    Baseline normalization:
      - Genome-wide diploid Tier 1 POLB/BER rate = ms['polb_ref_sSNVs_yr_total'] (4.17035 sSNVs/cell/yr)
        across 6.0e9 bp -> base per-bp rate r0 = 4.17035 / 6.0e9 sSNVs/bp/yr.
      - Partitioned physically into:
          * 50% direct local non-oxidative BER / POLB proton-transfer channel (G:C vs A:T asymmetry:
            G:C carries the full POLB G*T tautomer channel with weight 1.6667; A:T is thermally suppressed at 20% relative rate, weight 0.3333)
          * 50% endogenous oxidative G*+ hole-transport circuit routed by L * P_trap(i) from the
            exact GKSL pi-stack solver!
      - Circadian multiplier (relative to S0 flat unentrained clock = 1.020x vs aligned):
          * flat (S0): 1.000 relative to S0 (i.e., exact reference 4.17035 sSNVs/yr)
          * aligned young (24h solar): 1.000 / 1.019696 = 0.98068x (circadian synchronization protects!)
          * antiphase (chronic desynchrony): 1.130698 / 1.019696 = 1.10886x
          * aged_0_90 (integrated 0-90 yr lifetime drift from Module 3): 412.8222 / (368.0819 * 1.019696) = 1.09990x
      - Geomagnetic 50 uT CISS multiplier (acts ONLY on chiral G4 tetrad nodes, g4_mask=True):
          * Grounded directly in exact 12D 14N CISS escape yield Phi_f from m4_geomagnetic_ciss_coupling.csv:
            - off / hypomagnetic baseline (0.5 uT): Phi_f = 0.151031 (normalized = 1.000 at HMF/off)
            - earth_50uT (+50 uT): Phi_f = 0.190562 -> ratio = 0.190562 / 0.151031 = 1.26174x on G4 radical-escape oxidative flux!
            - polarity_minus50uT (-50 uT): Phi_f = 0.122385 -> ratio = 0.122385 / 0.151031 = 0.81033x
            - hmf_0p5uT (0.5 uT vs +50 uT): -20.74% relative drop from Earth 50 uT (-3.953 pct pts)
            - sq_50nT (+50 nT ripple on 50 uT): delta = +0.004336 pct pts -> ratio vs 50 uT = 1.000228x
      - Cosmic-ray G*+ / clustered-damage injection (routed through L * P_trap(i) pi-stack traps):
          * Uses exact certified ratio of cosmic ID8 / total ionizing burden vs Tier 1 from m4_environment_timeflow_budget.csv:
            rad_share = env_df.loc[cosmic_env, 'tier3_rad_ID8_pct'] / 100.0
            cosmic_added_mult = rad_share / (1.0 - rad_share)  (so cosmic share of total equals rad_share!)
            with Deep Sea = 0.00080, Sea Level = 0.00130, High Alt = 0.00624, ISS LEO = 0.51745, Mars GCR = 2.90625!
      - Excluded universal channels (S5: solar neutrino CEvNS + ISS SR/GR proper-time dilation):
          * Solar neutrino CEvNS = 1.4153e-14 / 4.17035 = 3.394e-15 fractional addition
          * Relativistic proper-time shift = 2.8453e-10 fractional scaling
    """
    L = len(seq)
    P_trap = gksl_res["P_trap"]
    purine = gksl_res["purine"]
    g4_mask = gksl_res["g4_mask"]

    # Base per-bp Tier 1 rate (sSNVs / bp / yr) anchored to 4.17035 / 6e9
    r0_bp_yr = ms["polb_ref_sSNVs_yr_total"] / 6.0e9

    # Base-pair local proton-tunneling / POLB non-oxidative weight (normalized to mean 1 at 50% GC)
    # G:C pairs carry full POLB tautomer pathway; A:T pairs are thermodynamically suppressed (0.20 relative)
    local_polb_w = np.where(purine == "G", 1.6667, 0.3333)
    # Sequence-routed oxidative BER weight via exact GKSL pi-stack hole trapping
    ox_circuit_w = L * P_trap

    # Partition Tier 1 into 50% local POLB + 50% endogenous oxidative pi-stack circuit
    local_rate = 0.50 * r0_bp_yr * local_polb_w
    ox_rate_base = 0.50 * r0_bp_yr * ox_circuit_w

    # 1. Astrodynamic Circadian multiplier (relative to S0 flat unentrained clock)
    flat_ref = ms["circadian_flat_vs_aligned"]  # 1.019696
    if circadian_mode == "flat":
        circ_mult = 1.0
    elif circadian_mode == "aligned":
        circ_mult = 1.0 / flat_ref
    elif circadian_mode == "antiphase":
        circ_mult = ms["circadian_antiphase_vs_aligned"] / flat_ref
    elif circadian_mode == "aged_0_90":
        # Exact integrated 0-90 yr ratio from certified Module 3 trajectories
        cum_flat = ms["age90_cum_POLB_aligned"] * flat_ref
        circ_mult = ms["age90_cum_POLB_aged"] / cum_flat
    else:
        raise ValueError(f"Unknown circadian_mode: {circadian_mode}")

    # 2. Geomagnetic 50 uT CISS modulation on chiral G4 nodes (from m4_geomagnetic_ciss_coupling.csv)
    phi_hmf = float(ciss_df.loc["Hypomagnetic_0p5uT_vs_50uT", "Phi_f_pert"])     # 0.1510311
    phi_50 = float(ciss_df.loc["Polarity_50uT_B_vs_minusB", "Phi_f_ref"])        # 0.1905618
    phi_m50 = float(ciss_df.loc["Polarity_50uT_B_vs_minusB", "Phi_f_pert"])      # 0.1223846
    phi_sq = float(ciss_df.loc["Quiet_Sq_Diurnal_50nT", "Phi_f_pert"])           # 0.1906051

    ciss_site_mult = np.ones(L, dtype=float)
    if magnetic_mode == "off" or magnetic_mode == "hmf_0p5uT":
        ciss_factor = 1.0
    elif magnetic_mode == "earth_50uT":
        ciss_factor = phi_50 / phi_hmf  # 1.26174x on chiral G4 radical-escape oxidation
    elif magnetic_mode == "polarity_minus50uT":
        ciss_factor = phi_m50 / phi_hmf  # 0.81033x
    elif magnetic_mode == "sq_50nT":
        # Marginal ripple alone on top of S0 (delta_Phi_f / Phi_f_ref = +0.0002275)
        ciss_factor = 1.0 + (phi_sq - phi_50) / phi_50
    else:
        raise ValueError(f"Unknown magnetic_mode: {magnetic_mode}")

    # Apply CISS modulation strictly to chiral G4 tetrad nodes (zero on non-G4 / shuffled controls!)
    ciss_site_mult[g4_mask] = ciss_factor

    # 3. Tier 3 Cosmic-Ray G*+ Injection routed through the GKSL pi-stack circuit
    if cosmic_env == "none":
        cosmic_ox_rate = np.zeros(L, dtype=float)
    else:
        rad_share = float(env_df.loc[cosmic_env, "tier3_rad_ID8_pct"]) / 100.0
        cosmic_mult = rad_share / (1.0 - rad_share)
        # Cosmic tracks deposit G*+ holes directly into DNA -> funnel via ox_circuit_w = L * P_trap
        cosmic_ox_rate = cosmic_mult * r0_bp_yr * ox_circuit_w

    # Combine per-site annual mutation rate (sSNVs / bp / yr)
    site_rate_yr = circ_mult * (local_rate + ox_rate_base * ciss_site_mult) + cosmic_ox_rate * ciss_site_mult

    # 4. Excluded Universal Channels (S5: solar neutrino CEvNS + ISS SR/GR proper-time dilation)
    if include_excluded_nulls:
        nu_frac = ms["m4_solar_neutrino_CEvNS_diploid_yr"] / ms["polb_ref_sSNVs_yr_total"]
        sr_gr_frac = ms["m4_iss_proper_time_offset"]
        site_rate_yr = site_rate_yr * (1.0 + sr_gr_frac + nu_frac)

    # Cumulative 90-yr substitutions across cohort_cells (10^6 neurons)
    site_cum90 = site_rate_yr * years * cohort_cells
    total_cum90 = float(np.sum(site_cum90))
    bits_per_locus_yr = float(np.sum(site_rate_yr)) * math.log2(3.0) * cohort_cells
    peak_site_idx = int(np.argmax(site_cum90))
    peak_site_share = float(site_cum90[peak_site_idx] / max(1e-30, total_cum90))
    gini_mut = gini_coefficient(site_cum90)

    return {
        "site_rate_yr": site_rate_yr,
        "site_cum90": site_cum90,
        "total_cum90": total_cum90,
        "bits_per_cohort_yr": bits_per_locus_yr,
        "peak_site_idx": peak_site_idx,
        "peak_site_share": peak_site_share,
        "gini_mut": gini_mut,
        "g4_sites": int(np.sum(g4_mask)),
    }


# ---------------------------------------------------------------------------
# 4. Main Execution
# ---------------------------------------------------------------------------

def main():
    t0 = time.time()
    print("=" * 78)
    print("MODULE 5: SEQUENCE-RESOLVED OPEN-QUANTUM DNA CIRCUITS,")
    print("EXTERNAL-SIGNAL INCLUDE/EXCLUDE ABLATION (S0-S7) & E. COLI LTEE AUDIT")
    print("=" * 78)

    ms, ciss_df, env_df, _ = load_certified_tier123_params()

    # --- Step 1: Extract verified real 60 bp human genomic loci from NCBI RefSeqGene ---
    hum_recs = json.loads(_read_text_maybe_gz(INPUTS_DIR / "human_refseqgenes.json"))
    seqs_by_acc = {}
    for r in hum_recs:
        acc = r["header"].split()[0].lstrip(">")
        seqs_by_acc[acc] = r["sequence"].upper()

    myc_full = seqs_by_acc["NG_007161.2"]
    kras_full = seqs_by_acc["NG_007524.2"]
    tp53_full = seqs_by_acc["NG_017013.2"]

    pu27_rc = "CCTTCCCCACCCTCCCCACCCTCCCCA"
    p_myc = myc_full.index(pu27_rc)
    h1_myc = revcomp(myc_full[p_myc - 16 : p_myc + len(pu27_rc) + 17])  # 60 bp

    kras_nhe_rc = revcomp("AGGGCGGTGTGGGAAGAGGGAAGAGGGGGAGG")
    p_kras = kras_full.index(kras_nhe_rc)
    h2_kras = revcomp(kras_full[p_kras - 14 : p_kras + len(kras_nhe_rc) + 14])  # 60 bp

    r248 = "ATGAACCGGAGGCCCATCCTC"
    p_tp53 = tp53_full.index(r248)
    h3_tp53 = tp53_full[p_tp53 - 20 : p_tp53 + len(r248) + 19]  # 60 bp

    # H4: Realistic non-repetitive human AT-rich intronic negative control from NG_007524.2
    # Require 0 GG, 0 CC, GC in [0.15, 0.25], no 6-mer tandem repeat like ATATAT
    h4_at = None
    h4_coord = None
    for i in range(10000, len(kras_full) - 60, 10):
        w = kras_full[i : i + 60]
        if "N" in w:
            continue
        gc = (w.count("G") + w.count("C")) / 60.0
        if (
            0.16 <= gc <= 0.24
            and w.count("GG") == 0
            and w.count("CC") == 0
            and "ATATAT" not in w
            and "TATATA" not in w
            and "AAAAAA" not in w
            and "TTTTTT" not in w
        ):
            h4_at = w
            h4_coord = f"NG_007524.2:{i+1}-{i+60}"
            break
    assert h4_at is not None, "Failed to find non-repetitive AT-rich human control"

    human_loci = [
        {
            "locus_id": "H1_MYC_NHE_1XAV",
            "label": "MYC NHE III1 (1XAV G4)",
            "coord": f"NG_007161.2:{p_myc-16+1}-{p_myc+len(pu27_rc)+17} (-)",
            "seq": h1_myc,
            "has_g4_expected": True,
        },
        {
            "locus_id": "H2_KRAS_NHE_G4",
            "label": "KRAS Promoter NHE (G4)",
            "coord": f"NG_007524.2:{p_kras-14+1}-{p_kras+len(kras_nhe_rc)+14} (-)",
            "seq": h2_kras,
            "has_g4_expected": True,
        },
        {
            "locus_id": "H3_TP53_R248_CpG",
            "label": "TP53 Exon 7 R248 (Duplex GG/CpG)",
            "coord": f"NG_017013.2:{p_tp53-20+1}-{p_tp53+len(r248)+19} (+)",
            "seq": h3_tp53,
            "has_g4_expected": False,
        },
        {
            "locus_id": "H4_Human_AT_Ctrl",
            "label": "Human AT-Rich Intronic Control",
            "coord": f"{h4_coord} (+)",
            "seq": h4_at,
            "has_g4_expected": False,
        },
    ]

    print("\n--- Verified 60 bp Real Human Genomic Loci ---")
    for loc in human_loci:
        s = loc["seq"]
        gc = (s.count("G") + s.count("C")) / len(s)
        g4_n = int(np.sum(find_g4_mask(s)))
        print(f"  {loc['locus_id']:18s} | {loc['coord']:28s} | GC={gc:.3f} | G4_G={g4_n:2d} | {s}")

    # --- Step 2: Benchmark Full L^2 GKSL vs Banded GKSL (B=5) & Verify C15 Physicality ---
    print("\n--- Step 2: Full L^2 GKSL Physicality Audit (C15) ---")
    max_prob_sum_err = 0.0
    min_eig_all = 1.0
    max_herm_err = 0.0
    max_band_diff = 0.0
    real_gksl = {}

    for loc in human_loci:
        res_full = solve_gksl_hole_transport(loc["seq"], band_width=None, check_psd=True)
        res_band = solve_gksl_hole_transport(loc["seq"], band_width=5, check_psd=False)
        band_diff = float(np.max(np.abs(res_full["P_trap"] - res_band["P_trap"])))
        max_band_diff = max(max_band_diff, band_diff)
        max_prob_sum_err = max(max_prob_sum_err, res_full["prob_sum_err"])
        min_eig_all = min(min_eig_all, res_full["min_eig_norm"])
        max_herm_err = max(max_herm_err, res_full["herm_err"])
        real_gksl[loc["locus_id"]] = res_full
        print(
            f"  {loc['locus_id']:18s} | sum_err={res_full['prob_sum_err']:.2e} "
            f"| min_eig={res_full['min_eig_norm']:.2e} | herm_err={res_full['herm_err']:.2e} "
            f"| full_vs_B5_diff={band_diff:.2e} | peak_P={np.max(res_full['P_trap']):.4f} "
            f"| Gini={gini_coefficient(res_full['P_trap']):.4f}"
        )

    # --- Step 3: Real vs. Fake Controls (N=200 Dinucleotide + N=200 Mononucleotide + Uncoupled Null) ---
    print("\n--- Step 3: Real vs. Matched Fake Controls (N=200 Dinucleotide & GC Shuffles) ---")
    N_SHUF = 200
    real_vs_fake_rows = []
    # Store one representative dinucleotide shuffle per locus for Figure 5 spatial comparison
    rep_shuf_data = {}

    for loc in human_loci:
        lid = loc["locus_id"]
        seq = loc["seq"]
        res_real = real_gksl[lid]
        p_real = res_real["P_trap"]
        gini_real = gini_coefficient(p_real)
        top5_real = float(np.sum(np.sort(p_real)[-5:]))
        peak_real = float(np.max(p_real))
        g4_real = int(np.sum(res_real["g4_mask"]))
        g4_share_real = float(np.sum(p_real[res_real["g4_mask"]])) if g4_real > 0 else 0.0
        m_real_s0 = compute_sequence_mutation_profile(seq, res_real, ms, ciss_df, env_df, "flat", "off", "none")
        m_real_s2a = compute_sequence_mutation_profile(seq, res_real, ms, ciss_df, env_df, "flat", "earth_50uT", "none")
        m_real_s6 = compute_sequence_mutation_profile(seq, res_real, ms, ciss_df, env_df, "aged_0_90", "earth_50uT", "Sea_Level_0m")
        real_s2a_pct = 100.0 * (m_real_s2a["total_cum90"] - m_real_s0["total_cum90"]) / m_real_s0["total_cum90"]

        # Uncoupled independent-site null (t_{i,i+1} = 0)
        res_unc = solve_gksl_hole_transport(seq, uncoupled_null=True, band_width=1)
        gini_unc = gini_coefficient(res_unc["P_trap"])
        top5_unc = float(np.sum(np.sort(res_unc["P_trap"])[-5:]))
        peak_unc = float(np.max(res_unc["P_trap"]))
        g4_share_unc = float(np.sum(res_unc["P_trap"][res_unc["g4_mask"]])) if g4_real > 0 else 0.0

        # N=200 Dinucleotide-preserved, Mononucleotide, and Strand-Balanced GC-Matched Duplex fake controls
        dinuc_ginis, dinuc_top5s, dinuc_peaks, dinuc_g4s, dinuc_g4_shares, dinuc_s2a_pcts = [], [], [], [], [], []
        dinuc_records = []
        mono_ginis, mono_top5s, mono_peaks, mono_g4_shares = [], [], [], []
        gcd_g4_shares, gcd_s2a_pcts, gcd_top5s = [], [], []

        for k in range(N_SHUF):
            ds = dinucleotide_shuffle(seq, RNG)
            dres = solve_gksl_hole_transport(ds, band_width=5)
            dp = dres["P_trap"]
            dg = gini_coefficient(dp)
            dg4 = int(np.sum(dres["g4_mask"]))
            dg4_sh = float(np.sum(dp[dres["g4_mask"]])) if dg4 > 0 else 0.0
            dm_s0 = compute_sequence_mutation_profile(ds, dres, ms, ciss_df, env_df, "flat", "off", "none")
            dm_s2a = compute_sequence_mutation_profile(ds, dres, ms, ciss_df, env_df, "flat", "earth_50uT", "none")
            ds2a = 100.0 * (dm_s2a["total_cum90"] - dm_s0["total_cum90"]) / dm_s0["total_cum90"]

            dinuc_ginis.append(dg)
            dinuc_top5s.append(float(np.sum(np.sort(dp)[-5:])))
            dinuc_peaks.append(float(np.max(dp)))
            dinuc_g4s.append(dg4)
            dinuc_g4_shares.append(dg4_sh)
            dinuc_s2a_pcts.append(ds2a)
            dinuc_records.append((dg, dg4, ds, dres))

            ms_seq = mononucleotide_shuffle(seq, RNG)
            mres = solve_gksl_hole_transport(ms_seq, band_width=5)
            mp = mres["P_trap"]
            mg4 = int(np.sum(mres["g4_mask"]))
            mono_ginis.append(gini_coefficient(mp))
            mono_top5s.append(float(np.sum(np.sort(mp)[-5:])))
            mono_peaks.append(float(np.max(mp)))
            mono_g4_shares.append(float(np.sum(mp[mres["g4_mask"]])) if mg4 > 0 else 0.0)

            gs_seq = strand_balanced_gc_fake(seq, RNG)
            gres = solve_gksl_hole_transport(gs_seq, band_width=5)
            gp = gres["P_trap"]
            gg4 = int(np.sum(gres["g4_mask"]))
            gg4_sh = float(np.sum(gp[gres["g4_mask"]])) if gg4 > 0 else 0.0
            gm_s0 = compute_sequence_mutation_profile(gs_seq, gres, ms, ciss_df, env_df, "flat", "off", "none")
            gm_s2a = compute_sequence_mutation_profile(gs_seq, gres, ms, ciss_df, env_df, "flat", "earth_50uT", "none")
            gs2a = 100.0 * (gm_s2a["total_cum90"] - gm_s0["total_cum90"]) / gm_s0["total_cum90"]
            gcd_g4_shares.append(gg4_sh)
            gcd_s2a_pcts.append(gs2a)
            gcd_top5s.append(float(np.sum(np.sort(gp)[-5:])))

        # Pick median-Gini dinucleotide shuffle (preferring 0 G4 sites, which is the modal non-G4 topology)
        med_gini = float(np.median(dinuc_ginis))
        zero_g4 = [rec for rec in dinuc_records if rec[1] == 0]
        pool = zero_g4 if zero_g4 else dinuc_records
        best_rec = min(pool, key=lambda rec: abs(rec[0] - med_gini))
        best_rep_seq, best_rep_res = best_rec[2], best_rec[3]
        rep_shuf_data[lid] = {"seq": best_rep_seq, "gksl": best_rep_res}

        # One-sided permutation p-values: P(fake >= real) with +1 pseudo-count
        p_val_dinuc_gini = (1 + sum(g >= gini_real for g in dinuc_ginis)) / (N_SHUF + 1)
        p_val_dinuc_top5 = (1 + sum(t >= top5_real for t in dinuc_top5s)) / (N_SHUF + 1)
        p_val_dinuc_peak = (1 + sum(pk >= peak_real for pk in dinuc_peaks)) / (N_SHUF + 1)
        p_val_dinuc_g4_share = (1 + sum(gs >= g4_share_real for gs in dinuc_g4_shares)) / (N_SHUF + 1)
        p_val_dinuc_s2a = (1 + sum(s2 >= real_s2a_pct for s2 in dinuc_s2a_pcts)) / (N_SHUF + 1)
        p_val_mono_top5 = (1 + sum(t >= top5_real for t in mono_top5s)) / (N_SHUF + 1)
        p_val_mono_g4_share = (1 + sum(gs >= g4_share_real for gs in mono_g4_shares)) / (N_SHUF + 1)
        p_val_gcd_g4_share = (1 + sum(gs >= g4_share_real for gs in gcd_g4_shares)) / (N_SHUF + 1)
        p_val_gcd_s2a = (1 + sum(s2 >= real_s2a_pct for s2 in gcd_s2a_pcts)) / (N_SHUF + 1)

        # Compare Full Earth (S6) vs All External Off (S0) on median G4-free dinuc fake
        m_fake_s0 = compute_sequence_mutation_profile(best_rep_seq, best_rep_res, ms, ciss_df, env_df, "flat", "off", "none")
        m_fake_s6 = compute_sequence_mutation_profile(best_rep_seq, best_rep_res, ms, ciss_df, env_df, "aged_0_90", "earth_50uT", "Sea_Level_0m")

        row = {
            "locus_id": lid,
            "label": loc["label"],
            "coord": loc["coord"],
            "length_bp": len(seq),
            "gc_frac": (seq.count("G") + seq.count("C")) / len(seq),
            "real_g4_sites": g4_real,
            "real_g4_trap_share": g4_share_real,
            "uncoupled_null_g4_share": g4_share_unc,
            "dinuc_fake_g4_trap_share_mean": float(np.mean(dinuc_g4_shares)),
            "perm_p_dinuc_g4_share": p_val_dinuc_g4_share,
            "perm_p_mono_g4_share": p_val_mono_g4_share,
            "gc_duplex_fake_g4_share_mean": float(np.mean(gcd_g4_shares)),
            "perm_p_gc_duplex_g4_share": p_val_gcd_g4_share,
            "real_S2a_50uT_CISS_pct": real_s2a_pct,
            "dinuc_fake_S2a_50uT_CISS_mean": float(np.mean(dinuc_s2a_pcts)),
            "perm_p_dinuc_S2a_CISS": p_val_dinuc_s2a,
            "gc_duplex_fake_S2a_50uT_CISS_mean": float(np.mean(gcd_s2a_pcts)),
            "perm_p_gc_duplex_S2a_CISS": p_val_gcd_s2a,
            "real_trap_gini": gini_real,
            "real_top5_trap_share": top5_real,
            "real_peak_trap_prob": peak_real,
            "dinuc_fake_gini_mean": float(np.mean(dinuc_ginis)),
            "dinuc_fake_gini_sd": float(np.std(dinuc_ginis, ddof=1)),
            "dinuc_fake_top5_mean": float(np.mean(dinuc_top5s)),
            "dinuc_fake_top5_sd": float(np.std(dinuc_top5s, ddof=1)),
            "dinuc_fake_peak_mean": float(np.mean(dinuc_peaks)),
            "dinuc_fake_g4_mean": float(np.mean(dinuc_g4s)),
            "perm_p_dinuc_gini": p_val_dinuc_gini,
            "perm_p_dinuc_top5": p_val_dinuc_top5,
            "perm_p_dinuc_peak": p_val_dinuc_peak,
            "mono_fake_top5_mean": float(np.mean(mono_top5s)),
            "perm_p_mono_top5": p_val_mono_top5,
            "uncoupled_null_gini": gini_unc,
            "uncoupled_null_top5": top5_unc,
            "uncoupled_null_peak": peak_unc,
            "real_S0_cum90_per1M": m_real_s0["total_cum90"],
            "real_S6_cum90_per1M": m_real_s6["total_cum90"],
            "real_S6_over_S0": m_real_s6["total_cum90"] / m_real_s0["total_cum90"],
            "fake_S0_cum90_per1M": m_fake_s0["total_cum90"],
            "fake_S6_cum90_per1M": m_fake_s6["total_cum90"],
            "fake_S6_over_S0": m_fake_s6["total_cum90"] / m_fake_s0["total_cum90"],
            "real_sequence": seq,
        }
        real_vs_fake_rows.append(row)
        print(
            f"  {lid:18s} | G4_sh={g4_share_real:.3f} vs GC_dup={np.mean(gcd_g4_shares):.3f}(p={p_val_gcd_g4_share:.4f}) "
            f"vs dinuc={np.mean(dinuc_g4_shares):.3f}(p={p_val_dinuc_g4_share:.4f}) "
            f"| 50uT={real_s2a_pct:+.2f}% vs GC_dup={np.mean(gcd_s2a_pcts):+.2f}%(p={p_val_gcd_s2a:.4f}) "
            f"| Top5={top5_real:.3f} vs Unc={top5_unc:.3f}"
        )

    df_rvf = pd.DataFrame(real_vs_fake_rows)
    df_rvf.to_csv(DATA_DIR / "m5_human_dna_circuits_real_vs_fake.csv", index=False)

    # --- Step 4: Centerpiece 8-Condition External-Signal Include/Exclude Ablation Matrix (S0-S7) ---
    print("\n--- Step 4: Centerpiece 8-Condition External-Signal Include/Exclude Ablation (S0-S7) ---")
    ablation_specs = [
        ("S0_All_External_OFF", "All External OFF (Tier 1 Isolated)", "flat", "off", "none", False),
        ("S1a_Circadian_Aligned_Only", "+ Circadian 24h Aligned ONLY", "aligned", "off", "none", False),
        ("S1b_Circadian_Antiphase_Only", "+ Circadian Antiphase ONLY", "antiphase", "off", "none", False),
        ("S1c_Circadian_Aged90_Only", "+ Circadian 0-90yr Drift ONLY", "aged_0_90", "off", "none", False),
        ("S2a_Geomagnetic_50uT_Only", "+ Geomagnetic +50 uT CISS ONLY", "flat", "earth_50uT", "none", False),
        ("S2b_Geomagnetic_PolarityFlip", "+ Geomagnetic -50 uT Flip ONLY", "flat", "polarity_minus50uT", "none", False),
        ("S2c_Hypomagnetic_0p5uT_Only", "+ Hypomagnetic 0.5 uT Shield ONLY", "flat", "hmf_0p5uT", "none", False),
        ("S3_Quiet_Sq_50nT_Null", "+ Quiet 50 nT Sq Ripple ONLY (Null)", "flat", "sq_50nT", "none", False),
        ("S4a_Cosmic_DeepSea_Only", "+ Cosmic Deep Sea 4,000m ONLY", "flat", "off", "Deep_Sea_4000m", False),
        ("S4b_Cosmic_SeaLevel_Only", "+ Cosmic Sea Level 0m ONLY", "flat", "off", "Sea_Level_0m", False),
        ("S4c_Cosmic_HighAlt_Only", "+ Cosmic High Alt 4,500m ONLY", "flat", "off", "High_Altitude_4500m", False),
        ("S4d_Cosmic_ISS_LEO_Only", "+ Cosmic ISS LEO 400km ONLY", "flat", "off", "ISS_LEO_400km", False),
        ("S4e_Cosmic_Mars_GCR_Only", "+ Cosmic Mars 1,000-d GCR ONLY", "flat", "off", "Mars_1000d_GCR", False),
        ("S5_Excluded_Neutrino_SRGR", "+ Solar Neutrino + SR/GR ONLY (Null)", "flat", "off", "none", True),
        ("S6_Full_Earth_SeaLevel", "FULL EARTH (Circ + 50 uT + Sea Cosmic)", "aged_0_90", "earth_50uT", "Sea_Level_0m", False),
        ("S7a_Full_Space_ISS_LEO", "FULL ISS LEO (Desync + 40 uT + SAA/LEO)", "antiphase", "earth_50uT", "ISS_LEO_400km", False),
        ("S7b_Full_Space_Mars_GCR", "FULL MARS GCR (Desync + 0.5 uT HMF + GCR)", "antiphase", "hmf_0p5uT", "Mars_1000d_GCR", False),
    ]

    ablation_rows = []
    # Run full ablation matrix on: H1_MYC_NHE_1XAV (real), H1_MYC_Dinuc_Fake, H3_TP53_R248_CpG (real), H4_Human_AT_Ctrl (real)
    ablation_targets = [
        ("H1_MYC_Real", "MYC 1XAV (Real G4)", h1_myc, real_gksl["H1_MYC_NHE_1XAV"]),
        ("H1_MYC_Dinuc_Fake", "MYC Dinuc-Shuffled (Fake)", rep_shuf_data["H1_MYC_NHE_1XAV"]["seq"], rep_shuf_data["H1_MYC_NHE_1XAV"]["gksl"]),
        ("H2_KRAS_Real", "KRAS NHE (Real G4)", h2_kras, real_gksl["H2_KRAS_NHE_G4"]),
        ("H3_TP53_Real", "TP53 R248 (Real Duplex)", h3_tp53, real_gksl["H3_TP53_R248_CpG"]),
        ("H4_AT_Ctrl_Real", "Human AT Control (Real)", h4_at, real_gksl["H4_Human_AT_Ctrl"]),
    ]

    # Also save site-by-site arrays for Figure 5B (H1_MYC_Real vs H1_MYC_Dinuc_Fake under S0, S6, S7b)
    fig5_site_profiles = {}

    for tid, tlabel, tseq, tgksl in ablation_targets:
        s0_res = compute_sequence_mutation_profile(tseq, tgksl, ms, ciss_df, env_df, "flat", "off", "none", False)
        s0_cum = s0_res["total_cum90"]
        for cid, clabel, cmode, mmode, cenv, ex_null in ablation_specs:
            res = compute_sequence_mutation_profile(tseq, tgksl, ms, ciss_df, env_df, cmode, mmode, cenv, ex_null)
            delta_cum = res["total_cum90"] - s0_cum
            rel_pct = 100.0 * delta_cum / s0_cum
            fold = res["total_cum90"] / s0_cum
            ablation_rows.append({
                "target_id": tid,
                "target_label": tlabel,
                "condition_id": cid,
                "condition_label": clabel,
                "circadian_mode": cmode,
                "magnetic_mode": mmode,
                "cosmic_env": cenv,
                "excluded_nulls_on": ex_null,
                "g4_sites": res["g4_sites"],
                "cum90_muts_per1M_cells": res["total_cum90"],
                "delta_vs_S0_per1M": delta_cum,
                "rel_shift_vs_S0_pct": rel_pct,
                "fold_vs_S0": fold,
                "bits_per_1M_cells_yr": res["bits_per_cohort_yr"],
                "hotspot_gini": res["gini_mut"],
                "peak_site_1idx": res["peak_site_idx"] + 1,
                "peak_site_share_pct": 100.0 * res["peak_site_share"],
            })
            if tid in ("H1_MYC_Real", "H1_MYC_Dinuc_Fake") and cid in (
                "S0_All_External_OFF", "S6_Full_Earth_SeaLevel", "S7b_Full_Space_Mars_GCR"
            ):
                fig5_site_profiles[f"{tid}__{cid}"] = res["site_cum90"].tolist()

    df_abl = pd.DataFrame(ablation_rows)
    df_abl.to_csv(DATA_DIR / "m5_external_signal_ablation_matrix.csv", index=False)

    print("  Key H1_MYC_Real Include/Exclude Shifts vs S0 (All External OFF):")
    sub_myc = df_abl[df_abl["target_id"] == "H1_MYC_Real"]
    for _, r in sub_myc.iterrows():
        print(
            f"    {r['condition_id']:30s} | cum90={r['cum90_muts_per1M_cells']:6.3f} "
            f"| shift={r['rel_shift_vs_S0_pct']:+10.5f}% | fold={r['fold_vs_S0']:.5f} | Gini={r['hotspot_gini']:.3f}"
        )

    # --- Step 5: Non-Local Circuit-Breaker Rewiring (Single Upstream Mutation -> Distal 5-30 bp Shift) ---
    print("\n--- Step 5: Non-Local Circuit-Breaker Rewiring (Coupled vs Uncoupled Independent-Site Null) ---")
    # Test on H1_MYC_NHE_1XAV:
    #   Inject hole upstream at site 18 (0-based, 1-based site 19, start of first GGGG run in Pu27)
    #   Introduce ONE single point mutation / circuit-breaker at x0 = 28 (0-based, 1-based G29T inside 3rd GGGG run)
    #   and also test a G*T wobble mismatch at x0 = 28.
    #   Measure site-by-site P_trap(x) and mutation rate shift at DISTAL downstream sites x >= x0 + 5 (5 to 30 bp away!)
    x_inj = 18  # 0-based (1-based site 19, first G of Pu27 GGGG run in h1_myc)
    x0_brk = 28  # 0-based (1-based site 29, central G inside 3rd GGGG run of Pu27)
    assert h1_myc[x_inj] == "G", f"Expected G at {x_inj}, got {h1_myc[x_inj]}"
    assert h1_myc[x0_brk] == "G", f"Expected G at {x0_brk}, got {h1_myc[x0_brk]}"
    h1_myc_sub = h1_myc[:x0_brk] + "T" + h1_myc[x0_brk + 1 :]  # Single G29T substitution at x0=28

    # Localized upstream hole injection rho0 = |x_inj><x_inj| (e.g. upstream oxidative/cosmic hit)
    rho0_inj = np.zeros(len(h1_myc), dtype=float)
    rho0_inj[x_inj] = 1.0

    # Also test uniform injection (whole-sequence endogenous/cosmic bombardment)
    rewire_rows = []
    for inj_label, rho0_vec in [("Localized_Upstream_x19", rho0_inj), ("Uniform_WholeLocus", None)]:
        wt_coupled = solve_gksl_hole_transport(h1_myc, rho0_diag=rho0_vec, band_width=None)
        sub_coupled = solve_gksl_hole_transport(h1_myc_sub, rho0_diag=rho0_vec, band_width=None)
        mis_coupled = solve_gksl_hole_transport(h1_myc, rho0_diag=rho0_vec, mismatch_pos=x0_brk, band_width=None)

        # Uncoupled independent-site null (t_{i,i+1} = 0)
        wt_unc = solve_gksl_hole_transport(h1_myc, rho0_diag=rho0_vec, uncoupled_null=True, band_width=1)
        sub_unc = solve_gksl_hole_transport(h1_myc_sub, rho0_diag=rho0_vec, uncoupled_null=True, band_width=1)
        mis_unc = solve_gksl_hole_transport(h1_myc, rho0_diag=rho0_vec, mismatch_pos=x0_brk, uncoupled_null=True, band_width=1)

        # Also evaluate under Full Earth (S6) and Mars GCR (S7b)
        m_wt_s6 = compute_sequence_mutation_profile(h1_myc, wt_coupled, ms, ciss_df, env_df, "aged_0_90", "earth_50uT", "Sea_Level_0m")
        m_sub_s6 = compute_sequence_mutation_profile(h1_myc_sub, sub_coupled, ms, ciss_df, env_df, "aged_0_90", "earth_50uT", "Sea_Level_0m")
        m_wt_s7 = compute_sequence_mutation_profile(h1_myc, wt_coupled, ms, ciss_df, env_df, "antiphase", "hmf_0p5uT", "Mars_1000d_GCR")
        m_sub_s7 = compute_sequence_mutation_profile(h1_myc_sub, sub_coupled, ms, ciss_df, env_df, "antiphase", "hmf_0p5uT", "Mars_1000d_GCR")

        for i in range(len(h1_myc)):
            dist = i - x0_brk
            p_wt = wt_coupled["P_trap"][i]
            p_sub = sub_coupled["P_trap"][i]
            p_mis = mis_coupled["P_trap"][i]
            rel_sub_pct = 100.0 * (p_sub - p_wt) / p_wt if p_wt > 1e-12 else 0.0
            rel_mis_pct = 100.0 * (p_mis - p_wt) / p_wt if p_wt > 1e-12 else 0.0

            u_wt = wt_unc["P_trap"][i]
            u_sub = sub_unc["P_trap"][i]
            rel_unc_pct = 100.0 * (u_sub - u_wt) / u_wt if u_wt > 1e-12 else 0.0

            s6_rel = 100.0 * (m_sub_s6["site_cum90"][i] - m_wt_s6["site_cum90"][i]) / max(1e-30, m_wt_s6["site_cum90"][i])
            s7_rel = 100.0 * (m_sub_s7["site_cum90"][i] - m_wt_s7["site_cum90"][i]) / max(1e-30, m_wt_s7["site_cum90"][i])

            rewire_rows.append({
                "injection_mode": inj_label,
                "site_1idx": i + 1,
                "wt_base": h1_myc[i],
                "dist_from_x0_bp": dist,
                "in_distal_5_30bp": (5 <= abs(dist) <= 30),
                "P_trap_WT": p_wt,
                "P_trap_SubG29T": p_sub,
                "P_trap_Mismatch29": p_mis,
                "rel_delta_SubG29T_pct": rel_sub_pct,
                "rel_delta_Mismatch29_pct": rel_mis_pct,
                "rel_delta_UncoupledNull_pct": rel_unc_pct,
                "S6_Earth_site_rel_shift_pct": s6_rel,
                "S7_Mars_site_rel_shift_pct": s7_rel,
            })

    df_rew = pd.DataFrame(rewire_rows)
    df_rew.to_csv(DATA_DIR / "m5_circuit_breaker_nonlocal_rewiring.csv", index=False)

    # Summarize distal (5-30 bp) circuit-breaker shifts
    for inj_label in ["Localized_Upstream_x19", "Uniform_WholeLocus"]:
        sub = df_rew[(df_rew["injection_mode"] == inj_label) & (df_rew["in_distal_5_30bp"])]
        # Focus on distal G sites (where P_trap_WT > 1e-4)
        sub_g = sub[sub["P_trap_WT"] > 1e-4]
        max_sub_shift = float(sub_g["rel_delta_SubG29T_pct"].abs().max()) if len(sub_g) else 0.0
        max_mis_shift = float(sub_g["rel_delta_Mismatch29_pct"].abs().max()) if len(sub_g) else 0.0
        max_unc_shift = float(sub["rel_delta_UncoupledNull_pct"].abs().max())
        max_s6_shift = float(sub_g["S6_Earth_site_rel_shift_pct"].abs().max()) if len(sub_g) else 0.0
        max_s7_shift = float(sub_g["S7_Mars_site_rel_shift_pct"].abs().max()) if len(sub_g) else 0.0
        # Downstream sum (i >= x0_brk + 5)
        ds = df_rew[(df_rew["injection_mode"] == inj_label) & (df_rew["dist_from_x0_bp"] >= 5)]
        ds_wt = float(ds["P_trap_WT"].sum())
        ds_sub = float(ds["P_trap_SubG29T"].sum())
        ds_mis = float(ds["P_trap_Mismatch29"].sum())
        print(
            f"  {inj_label:24s} | Distal(5-30bp) max|dP| SubG29T={max_sub_shift:6.2f}% "
            f"| Mismatch={max_mis_shift:6.2f}% | UncoupledNull={max_unc_shift:.2e}% "
            f"| DownstreamSum WT={ds_wt:.4f} -> Sub={ds_sub:.4f} ({100*(ds_sub-ds_wt)/max(1e-12,ds_wt):+.1f}%) "
            f"| Mis={ds_mis:.4f} ({100*(ds_mis-ds_wt)/max(1e-12,ds_wt):+.1f}%) | S6_max={max_s6_shift:.1f}% S7_max={max_s7_shift:.1f}%"
        )

    # --- Step 6: Module 5B — Empirical E. coli REL606 LTEE Neutral & Mutator Validation (SI) ---
    print("\n--- Step 6: Empirical E. coli REL606 LTEE Neutral & Mutator Circuit Validation ---")
    rel_seq = json.loads(_read_text_maybe_gz(INPUTS_DIR / "rel606.json"))[0]["sequence"].upper()
    L_rel = len(rel_seq)

    pop_classes = {
        "m1": "Oxidative_mutT", "p6": "Oxidative_mutT",
        "m2": "MMR_null", "m3": "MMR_null", "m4": "MMR_null", "p3": "MMR_null",
        "m5": "Non_mutator", "m6": "Non_mutator", "p1": "Non_mutator",
        "p2": "Non_mutator", "p4": "Non_mutator", "p5": "Non_mutator",
    }

    # Parse ALL PASS SNPs across all 12 populations, verifying 100% ref match
    all_snps = []
    n_total_pass = 0
    n_ref_exact = 0
    for pop, pcls in pop_classes.items():
        fpath = LTEE_DIR / f"{pop}_annotated_timecourse.txt"
        for idx_l, line in enumerate(_read_text_maybe_gz(fpath).splitlines()):
            if idx_l == 0:
                continue
            parts = [x.strip() for x in line.split(",")]
            if len(parts) < 13 or parts[12] != "PASS":
                continue
            allele = parts[2]
            if "->" not in allele:
                continue
            ref, alt = allele.split("->")
            if len(ref) != 1 or len(alt) != 1 or ref not in "ACGT" or alt not in "ACGT":
                continue
            pos = int(parts[0])
            n_total_pass += 1
            if 1 <= pos <= L_rel and rel_seq[pos - 1] == ref:
                n_ref_exact += 1
            else:
                continue
            ann = parts[3]
            is_neutral = ann in ("synonymous", "noncoding")
            all_snps.append((pop, pcls, pos, ref, alt, ann, is_neutral))

    ref_match_pct = 100.0 * n_ref_exact / max(1, n_total_pass)
    print(f"  Parsed {n_total_pass:,} PASS SNPs across 12 LTEE populations; REL606 exact ref match = {ref_match_pct:.2f}%")

    # Helper to score the central position (index 20 in 41 bp window) with exact GKSL pi-stack solver
    def score_rel606_center(pos_1idx: int) -> tuple[float, bool, str]:
        c0 = pos_1idx - 1
        win = rel_seq[c0 - 20 : c0 + 21]
        res = solve_gksl_hole_transport(win, band_width=3)
        center_p = float(res["P_trap"][20]) * 41.0  # Normalized relative to uniform 1/41
        # Check if central base sits in 5'-GG-3' or 5'-GGG-3' (on carrier strand)
        b = win[20]
        in_gg = (b == "G" and (win[21] == "G" or win[19] == "G")) or (b == "C" and (win[21] == "C" or win[19] == "C"))
        return center_p, in_gg, win

    # Build clean mechanism-stratified neutral test cohorts (deduplicated by (pop, pos), interior >=25 bp from ends)
    def get_unique_positions(filt_fn):
        seen = set()
        out = []
        for row in all_snps:
            pop, pcls, pos, ref, alt, ann, is_neutral = row
            if pos <= 25 or pos >= L_rel - 25:
                continue
            if filt_fn(row) and (pop, pos) not in seen:
                seen.add((pop, pos))
                out.append(row)
        return out

    # Define 5 pre-registered empirical LTEE neutral strata:
    # 1. Direct duplex G*+ -> 8-oxoG oxidation (neutral G->T / C->A across all 12 populations)
    # 2. Non-mutator neutral G:C substitutions (all G/C -> any across 6 ancestral-repair lines)
    # 3. MMR-null neutral G:C -> A:T transitions (polymerase G*T / A*C mismatch spectra, sampled N=500)
    # 4. Negative mechanism control: mutT neutral A->C / T->G (cytosolic 8-oxo-dGTP pool, NOT duplex pi-stack, sampled N=500)
    # 5. Selected nonsynonymous G->T / C->A (for transparent contrast against neutral sites)
    strata_defs = [
        ("LTEE_Neutral_GC_to_TA_DirectOx", "Neutral G:C->T:A (Direct Duplex 8-oxoG, 12 pops)",
         lambda r: r[6] and ((r[3] == "G" and r[4] == "T") or (r[3] == "C" and r[4] == "A")), "GC", 600),
        ("LTEE_NonMutator_Neutral_GC", "Non-Mutator Neutral G:C Substitutions (6 pops)",
         lambda r: r[6] and r[1] == "Non_mutator" and r[3] in ("G", "C"), "GC", 600),
        ("LTEE_MMRnull_Neutral_GC_to_AT", "MMR-Null Neutral G:C->A:T Transitions (4 pops)",
         lambda r: r[6] and r[1] == "MMR_null" and ((r[3] == "G" and r[4] == "A") or (r[3] == "C" and r[4] == "T")), "GC", 500),
        ("LTEE_mutT_Neutral_AT_to_CG_PoolCtrl", "mutT Neutral A:T->C:G (Cytosolic Pool Control)",
         lambda r: r[6] and r[1] == "Oxidative_mutT" and ((r[3] == "A" and r[4] == "C") or (r[3] == "T" and r[4] == "G")), "AT", 500),
        ("LTEE_Selected_Missense_GC_to_TA", "Selected Missense G:C->T:A (Selection Contrast)",
         lambda r: (not r[6]) and r[5] == "missense" and ((r[3] == "G" and r[4] == "T") or (r[3] == "C" and r[4] == "A")), "GC", 500),
    ]

    # Pre-sample matched REL606 genomic background pools (N=1,000 G/C sites and N=1,000 A/T sites)
    bg_gc_pos = []
    while len(bg_gc_pos) < 1000:
        p = int(RNG.integers(30, L_rel - 30))
        if rel_seq[p - 1] in ("G", "C"):
            bg_gc_pos.append(p)
    bg_at_pos = []
    while len(bg_at_pos) < 1000:
        p = int(RNG.integers(30, L_rel - 30))
        if rel_seq[p - 1] in ("A", "T"):
            bg_at_pos.append(p)

    bg_gc_scores = np.array([score_rel606_center(p)[0] for p in bg_gc_pos], dtype=float)
    bg_gc_gg = np.array([score_rel606_center(p)[1] for p in bg_gc_pos], dtype=bool)
    bg_at_scores = np.array([score_rel606_center(p)[0] for p in bg_at_pos], dtype=float)

    ltee_rows = []
    ltee_plot_scores = {"BG_GC": bg_gc_scores.tolist(), "BG_AT": bg_at_scores.tolist()}

    for sid, slabel, filt_fn, base_grp, max_n in strata_defs:
        items = get_unique_positions(filt_fn)
        n_total_avail = len(items)
        if len(items) > max_n:
            sel_idx = RNG.choice(len(items), size=max_n, replace=False)
            items = [items[i] for i in sel_idx]

        obs_scores = []
        obs_gg = []
        shuf_scores = []
        for it in items:
            sc, is_gg, win = score_rel606_center(it[2])
            obs_scores.append(sc)
            obs_gg.append(is_gg)
            # Dinucleotide-shuffled control preserving the exact central base
            sh = dinucleotide_shuffle(win, RNG)
            # Enforce exact same central base type (GC vs AT) by checking; if changed, resample up to 15x
            for _ in range(15):
                if sh[20] == win[20]:
                    break
                sh = dinucleotide_shuffle(win, RNG)
            if sh[20] != win[20]:
                # Keep central base fixed, shuffle left and right flanks preserving dinucleotides
                sh = dinucleotide_shuffle(win[:20], RNG) + win[20] + dinucleotide_shuffle(win[21:], RNG)
            sh_res = solve_gksl_hole_transport(sh, band_width=3)
            shuf_scores.append(float(sh_res["P_trap"][20]) * 41.0)

        obs_arr = np.asarray(obs_scores, dtype=float)
        shuf_arr = np.asarray(shuf_scores, dtype=float)
        bg_arr = bg_gc_scores if base_grp == "GC" else bg_at_scores

        # Two-sided Mann-Whitney U vs genomic background and vs dinuc-shuffled flanks
        u_bg, p_mwu_bg = mannwhitneyu(obs_arr, bg_arr, alternative="two-sided")
        auroc_bg = float(u_bg / (len(obs_arr) * len(bg_arr)))
        u_sh, p_mwu_sh = mannwhitneyu(obs_arr, shuf_arr, alternative="two-sided")

        # Permutation test (N=1,000) on mean difference vs genomic background
        combined = np.concatenate([obs_arr, bg_arr])
        n_obs = len(obs_arr)
        obs_diff = float(np.mean(obs_arr) - np.mean(bg_arr))
        perm_ge = 0
        for _ in range(1000):
            perm = RNG.permutation(combined)
            d_perm = float(np.mean(perm[:n_obs]) - np.mean(perm[n_obs:]))
            if abs(d_perm) >= abs(obs_diff):
                perm_ge += 1
        p_perm_bg = (1 + perm_ge) / 1001.0

        # Top-decile enrichment over background 90th percentile
        q90 = float(np.quantile(bg_arr, 0.90))
        top10_obs = float(np.mean(obs_arr >= q90))
        top10_bg = float(np.mean(bg_arr >= q90))
        top10_enrich = top10_obs / max(1e-9, top10_bg)

        ltee_plot_scores[sid] = obs_arr.tolist()
        row = {
            "stratum_id": sid,
            "stratum_label": slabel,
            "base_group": base_grp,
            "n_available": n_total_avail,
            "n_scored": n_obs,
            "obs_mean_trap_norm": float(np.mean(obs_arr)),
            "obs_median_trap_norm": float(np.median(obs_arr)),
            "bg_mean_trap_norm": float(np.mean(bg_arr)),
            "bg_median_trap_norm": float(np.median(bg_arr)),
            "shuf_mean_trap_norm": float(np.mean(shuf_arr)),
            "mean_ratio_vs_bg": float(np.mean(obs_arr) / max(1e-12, np.mean(bg_arr))),
            "mean_ratio_vs_shuf": float(np.mean(obs_arr) / max(1e-12, np.mean(shuf_arr))),
            "auroc_vs_bg": auroc_bg,
            "top_decile_enrichment": top10_enrich,
            "obs_gg_context_pct": 100.0 * float(np.mean(obs_gg)),
            "bg_gg_context_pct": 100.0 * float(np.mean(bg_gc_gg)) if base_grp == "GC" else 0.0,
            "mwu_p_vs_bg": float(p_mwu_bg),
            "perm_p_vs_bg": float(p_perm_bg),
            "mwu_p_vs_shuf": float(p_mwu_sh),
        }
        ltee_rows.append(row)
        print(
            f"  {sid:36s} | n={n_obs:3d}/{n_total_avail:4d} | obs={row['obs_mean_trap_norm']:.3f} "
            f"vs bg={row['bg_mean_trap_norm']:.3f} (ratio={row['mean_ratio_vs_bg']:.3f}x, AUROC={auroc_bg:.3f}, "
            f"p_MWU={p_mwu_bg:.3e}, p_perm={p_perm_bg:.4f}) | GG={row['obs_gg_context_pct']:.1f}% vs {row['bg_gg_context_pct']:.1f}%"
        )

    # Also test proximal pairs (<= 30 bp apart in same population) for circuit-rewiring shifts!
    by_pop = collections.defaultdict(list)
    for r in all_snps:
        by_pop[r[0]].append(r)

    prox_shifts_abs = []
    prox_shifts_signed = []
    n_prox_pairs = 0
    for pop, rows_p in by_pop.items():
        rows_p.sort(key=lambda x: x[2])
        for k in range(len(rows_p) - 1):
            p1, ref1, alt1 = rows_p[k][2], rows_p[k][3], rows_p[k][4]
            p2, ref2, alt2 = rows_p[k + 1][2], rows_p[k + 1][3], rows_p[k + 1][4]
            dist = p2 - p1
            if 5 <= dist <= 30 and p1 > 30 and p2 < L_rel - 30 and ref2 in ("G", "C"):
                n_prox_pairs += 1
                if len(prox_shifts_abs) < 150:
                    # Extract 41 bp window centered on p2, compare WT vs mutated p1
                    c2 = p2 - 1
                    win_wt = rel_seq[c2 - 20 : c2 + 21]
                    idx1 = 20 - dist
                    if 0 <= idx1 < 41 and win_wt[idx1] == ref1:
                        win_mut = win_wt[:idx1] + alt1 + win_wt[idx1 + 1 :]
                        rw = solve_gksl_hole_transport(win_wt, band_width=3)["P_trap"][20]
                        rm = solve_gksl_hole_transport(win_mut, band_width=3)["P_trap"][20]
                        if rw > 1e-8:
                            rel_d = 100.0 * (rm - rw) / rw
                            prox_shifts_signed.append(rel_d)
                            prox_shifts_abs.append(abs(rel_d))

    print(
        f"\n  LTEE proximal pairs (5-30 bp apart in same lineage, target G/C): "
        f"total={n_prox_pairs}, evaluated={len(prox_shifts_abs)}, "
        f"median|dP|={np.median(prox_shifts_abs):.2f}%, mean|dP|={np.mean(prox_shifts_abs):.2f}%, "
        f"mean_signed={np.mean(prox_shifts_signed):+.2f}%"
    )

    df_ltee = pd.DataFrame(ltee_rows)
    df_ltee.to_csv(DATA_DIR / "m5_ecoli_ltee_neutral_validation.csv", index=False)

    # Save plotting auxiliary cache to DATA_DIR so generate_figures.py stays fast & exact
    plot_cache = {
        "fig5_site_profiles": fig5_site_profiles,
        "h1_myc_seq": h1_myc,
        "h1_myc_fake_seq": rep_shuf_data["H1_MYC_NHE_1XAV"]["seq"],
        "h1_myc_g4_mask": real_gksl["H1_MYC_NHE_1XAV"]["g4_mask"].tolist(),
        "x_inj_1idx": x_inj + 1,
        "x0_brk_1idx": x0_brk + 1,
        "ltee_plot_scores": ltee_plot_scores,
        "prox_pairs_summary": {
            "total_pairs": n_prox_pairs,
            "n_evaluated": len(prox_shifts_abs),
            "median_abs_shift_pct": float(np.median(prox_shifts_abs)) if prox_shifts_abs else 0.0,
            "mean_abs_shift_pct": float(np.mean(prox_shifts_abs)) if prox_shifts_abs else 0.0,
            "mean_signed_shift_pct": float(np.mean(prox_shifts_signed)) if prox_shifts_signed else 0.0,
            "shifts_abs": prox_shifts_abs,
        },
    }
    (DATA_DIR / "module5_plot_cache.json").write_text(json.dumps(plot_cache, indent=2))

    # --- Step 7: Evaluate Pre-Registered Verification Gates C15-C19 & Update Master Summary JSON ---
    myc_row = df_rvf[df_rvf["locus_id"] == "H1_MYC_NHE_1XAV"].iloc[0]
    kras_row = df_rvf[df_rvf["locus_id"] == "H2_KRAS_NHE_G4"].iloc[0]
    at_row = df_rvf[df_rvf["locus_id"] == "H4_Human_AT_Ctrl"].iloc[0]

    sub_loc_distal = df_rew[(df_rew["injection_mode"] == "Localized_Upstream_x19") & (df_rew["in_distal_5_30bp"])]
    max_distal_coupled = float(sub_loc_distal[sub_loc_distal["P_trap_WT"] > 1e-4]["rel_delta_SubG29T_pct"].abs().max())
    max_distal_uncoupled = float(sub_loc_distal["rel_delta_UncoupledNull_pct"].abs().max())

    myc_abl = df_abl[df_abl["target_id"] == "H1_MYC_Real"].set_index("condition_id")
    fake_abl = df_abl[df_abl["target_id"] == "H1_MYC_Dinuc_Fake"].set_index("condition_id")

    c15 = (max_prob_sum_err < 1e-12) and (min_eig_all >= -1e-12) and (max_herm_err < 1e-12)
    c16 = (
        (float(myc_row["perm_p_gc_duplex_g4_share"]) < 0.01)
        and (float(myc_row["perm_p_gc_duplex_S2a_CISS"]) < 0.01)
        and (float(kras_row["perm_p_gc_duplex_g4_share"]) < 0.01)
        and (float(kras_row["perm_p_gc_duplex_S2a_CISS"]) < 0.01)
        and (float(myc_row["real_top5_trap_share"]) > 2.0 * float(myc_row["uncoupled_null_top5"]))
        and (float(kras_row["real_top5_trap_share"]) > 2.0 * float(kras_row["uncoupled_null_top5"]))
        and (int(at_row["real_g4_sites"]) == 0)
    )
    c17 = (max_distal_coupled > 5.0) and (max_distal_uncoupled < 1e-10)
    c18 = (
        float(myc_abl.loc["S4a_Cosmic_DeepSea_Only", "cum90_muts_per1M_cells"])
        < float(myc_abl.loc["S4b_Cosmic_SeaLevel_Only", "cum90_muts_per1M_cells"])
        < float(myc_abl.loc["S4c_Cosmic_HighAlt_Only", "cum90_muts_per1M_cells"])
        < float(myc_abl.loc["S4d_Cosmic_ISS_LEO_Only", "cum90_muts_per1M_cells"])
        < float(myc_abl.loc["S4e_Cosmic_Mars_GCR_Only", "cum90_muts_per1M_cells"])
        and abs(float(myc_abl.loc["S2a_Geomagnetic_50uT_Only", "rel_shift_vs_S0_pct"])) > 5.0
        and abs(float(fake_abl.loc["S2a_Geomagnetic_50uT_Only", "rel_shift_vs_S0_pct"])) < 1e-9
        and abs(float(myc_abl.loc["S3_Quiet_Sq_50nT_Null", "rel_shift_vs_S0_pct"])) < 0.02
        and abs(float(myc_abl.loc["S5_Excluded_Neutrino_SRGR", "rel_shift_vs_S0_pct"])) < 1e-7
    )
    c19 = (ref_match_pct == 100.0) and (len(df_ltee) == 5) and (n_total_pass > 25000)

    master_path = DATA_DIR / "polb_oqs_master_summary.json"
    master = json.loads(master_path.read_text())
    master["checks"]["C15_Module5_GKSL_circuit_trace_and_PSD_exact"] = bool(c15)
    master["checks"]["C16_Module5_Real_MYC_KRAS_vs_GCduplex_fake_and_uncoupled_null"] = bool(c16)
    master["checks"].pop("C16_Module5_Real_MYC_vs_dinuc_fake_and_uncoupled_null", None)
    master["checks"]["C17_Module5_Nonlocal_circuit_breaker_5_30bp_vs_zero_null"] = bool(c17)
    master["checks"]["C18_Module5_External_signal_ablation_S0_to_S7_exact"] = bool(c18)
    master["checks"]["C19_Module5_Ecoli_REL606_LTEE_100pct_ref_and_neutral_audit"] = bool(c19)

    n_pass = sum(1 for v in master["checks"].values() if v)
    n_tot = len(master["checks"])
    master["all_checks_passed"] = (n_pass == n_tot)
    master["passed_count"] = f"{n_pass}/{n_tot}"

    hm = master["headline_metrics"]
    hm["m5_gksl_max_prob_sum_err"] = max_prob_sum_err
    hm["m5_gksl_min_eig_norm"] = min_eig_all
    hm["m5_gksl_full_vs_B5_max_diff"] = max_band_diff
    hm["m5_myc_real_g4_trap_share"] = float(myc_row["real_g4_trap_share"])
    hm["m5_myc_gc_duplex_fake_g4_share_mean"] = float(myc_row["gc_duplex_fake_g4_share_mean"])
    hm["m5_myc_perm_p_gc_duplex_g4_share"] = float(myc_row["perm_p_gc_duplex_g4_share"])
    hm["m5_myc_perm_p_gc_duplex_S2a_CISS"] = float(myc_row["perm_p_gc_duplex_S2a_CISS"])
    hm["m5_myc_dinuc_fake_g4_trap_share_mean"] = float(myc_row["dinuc_fake_g4_trap_share_mean"])
    hm["m5_myc_perm_p_dinuc_g4_share"] = float(myc_row["perm_p_dinuc_g4_share"])
    hm["m5_myc_perm_p_dinuc_S2a_CISS"] = float(myc_row["perm_p_dinuc_S2a_CISS"])
    hm["m5_kras_real_g4_trap_share"] = float(kras_row["real_g4_trap_share"])
    hm["m5_kras_gc_duplex_fake_g4_share_mean"] = float(kras_row["gc_duplex_fake_g4_share_mean"])
    hm["m5_kras_perm_p_gc_duplex_g4_share"] = float(kras_row["perm_p_gc_duplex_g4_share"])
    hm["m5_kras_perm_p_dinuc_g4_share"] = float(kras_row["perm_p_dinuc_g4_share"])
    hm["m5_myc_real_gini"] = float(myc_row["real_trap_gini"])
    hm["m5_myc_dinuc_fake_gini_mean"] = float(myc_row["dinuc_fake_gini_mean"])
    hm["m5_myc_real_top5_share"] = float(myc_row["real_top5_trap_share"])
    hm["m5_myc_dinuc_fake_top5_mean"] = float(myc_row["dinuc_fake_top5_mean"])
    hm["m5_myc_uncoupled_top5_share"] = float(myc_row["uncoupled_null_top5"])
    hm["m5_myc_perm_p_dinuc_gini"] = float(myc_row["perm_p_dinuc_gini"])
    hm["m5_myc_perm_p_dinuc_top5"] = float(myc_row["perm_p_dinuc_top5"])
    hm["m5_kras_perm_p_dinuc_top5"] = float(kras_row["perm_p_dinuc_top5"])
    hm["m5_myc_S0_cum90_per1M"] = float(myc_abl.loc["S0_All_External_OFF", "cum90_muts_per1M_cells"])
    hm["m5_myc_S1a_aligned_pct"] = float(myc_abl.loc["S1a_Circadian_Aligned_Only", "rel_shift_vs_S0_pct"])
    hm["m5_myc_S1b_antiphase_pct"] = float(myc_abl.loc["S1b_Circadian_Antiphase_Only", "rel_shift_vs_S0_pct"])
    hm["m5_myc_S1c_aged90_pct"] = float(myc_abl.loc["S1c_Circadian_Aged90_Only", "rel_shift_vs_S0_pct"])
    hm["m5_myc_S2a_50uT_CISS_pct"] = float(myc_abl.loc["S2a_Geomagnetic_50uT_Only", "rel_shift_vs_S0_pct"])
    hm["m5_myc_S2b_polarity_flip_pct"] = float(myc_abl.loc["S2b_Geomagnetic_PolarityFlip", "rel_shift_vs_S0_pct"])
    hm["m5_myc_S3_Sq_50nT_pct"] = float(myc_abl.loc["S3_Quiet_Sq_50nT_Null", "rel_shift_vs_S0_pct"])
    hm["m5_myc_S4b_sea_cosmic_pct"] = float(myc_abl.loc["S4b_Cosmic_SeaLevel_Only", "rel_shift_vs_S0_pct"])
    hm["m5_myc_S4c_mountain_cosmic_pct"] = float(myc_abl.loc["S4c_Cosmic_HighAlt_Only", "rel_shift_vs_S0_pct"])
    hm["m5_myc_S4d_ISS_cosmic_pct"] = float(myc_abl.loc["S4d_Cosmic_ISS_LEO_Only", "rel_shift_vs_S0_pct"])
    hm["m5_myc_S4e_Mars_cosmic_pct"] = float(myc_abl.loc["S4e_Cosmic_Mars_GCR_Only", "rel_shift_vs_S0_pct"])
    hm["m5_myc_S5_neutrino_SRGR_pct"] = float(myc_abl.loc["S5_Excluded_Neutrino_SRGR", "rel_shift_vs_S0_pct"])
    hm["m5_myc_S6_Full_Earth_pct"] = float(myc_abl.loc["S6_Full_Earth_SeaLevel", "rel_shift_vs_S0_pct"])
    hm["m5_myc_S7a_Full_ISS_pct"] = float(myc_abl.loc["S7a_Full_Space_ISS_LEO", "rel_shift_vs_S0_pct"])
    hm["m5_myc_S7b_Full_Mars_pct"] = float(myc_abl.loc["S7b_Full_Space_Mars_GCR", "rel_shift_vs_S0_pct"])
    hm["m5_fake_S2a_50uT_CISS_pct"] = float(fake_abl.loc["S2a_Geomagnetic_50uT_Only", "rel_shift_vs_S0_pct"])
    hm["m5_circuit_breaker_max_distal_shift_pct"] = max_distal_coupled
    hm["m5_circuit_breaker_uncoupled_null_pct"] = max_distal_uncoupled
    hm["m5_ltee_total_pass_snps"] = n_total_pass
    hm["m5_ltee_ref_match_pct"] = ref_match_pct
    hm["m5_ltee_prox_pairs_total"] = n_prox_pairs
    hm["m5_ltee_prox_median_abs_shift_pct"] = float(np.median(prox_shifts_abs)) if prox_shifts_abs else 0.0

    # Add key LTEE neutral stratum metrics
    ltee_idx = df_ltee.set_index("stratum_id")
    for k_id in ["LTEE_Neutral_GC_to_TA_DirectOx", "LTEE_NonMutator_Neutral_GC", "LTEE_MMRnull_Neutral_GC_to_AT", "LTEE_mutT_Neutral_AT_to_CG_PoolCtrl"]:
        hm[f"m5_{k_id}_ratio"] = float(ltee_idx.loc[k_id, "mean_ratio_vs_bg"])
        hm[f"m5_{k_id}_auroc"] = float(ltee_idx.loc[k_id, "auroc_vs_bg"])
        hm[f"m5_{k_id}_p_mwu"] = float(ltee_idx.loc[k_id, "mwu_p_vs_bg"])

    master_path.write_text(json.dumps(master, indent=2))

    print("\n" + "=" * 78)
    print(f"CERTIFICATION SUMMARY: {master['passed_count']} CHECKS PASSED ({time.time()-t0:.1f}s)")
    for k in ["C15_Module5_GKSL_circuit_trace_and_PSD_exact",
              "C16_Module5_Real_MYC_KRAS_vs_GCduplex_fake_and_uncoupled_null",
              "C17_Module5_Nonlocal_circuit_breaker_5_30bp_vs_zero_null",
              "C18_Module5_External_signal_ablation_S0_to_S7_exact",
              "C19_Module5_Ecoli_REL606_LTEE_100pct_ref_and_neutral_audit"]:
        print(f"  {k:60s}: {'PASS' if master['checks'][k] else 'FAIL'}")
    print("=" * 78)


if __name__ == "__main__":
    main()
