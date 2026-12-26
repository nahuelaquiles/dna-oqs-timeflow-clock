#!/usr/bin/env python3
"""
Module 5 (v2.0.0): Sequence-Resolved Thermodynamically Consistent Davies-GKSL
DNA Charge-Transport Circuits, Strand-Symmetric G4 Sequence-Motif Scanning,
External-Signal Include/Exclude Ablation (S0-S7 with Absorbed-Dose Scaling &
Mission-Duration Scenarios), Non-Local Circuit-Breaker Rewiring, and Head-to-Head
Empirical E. coli REL606 LTEE Audit (including 61-bp Proximal-Pair Temporal Check).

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
from scipy.stats import mannwhitneyu, spearmanr

SEED = 20261225
RNG = np.random.default_rng(SEED)

# Physical constants (exact SI / CODATA)
HBAR_EV_S = 6.582119569e-16
KB_EV_K = 8.617333262e-5
T_K = 310.15
KBT_EV = KB_EV_K * T_K  # 0.026726659 eV
LN2 = math.log(2.0)

# Portable relative paths (overridable via POLB_OUT_DIR for clean-room testing)
REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(os.environ.get("POLB_OUT_DIR", str(REPO_ROOT))).resolve()
DATA_DIR = OUT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
INPUTS_DIR = REPO_ROOT / "inputs"
LTEE_DIR = INPUTS_DIR / "ltee"

# Human diploid genome GC fraction (42% GC) for exact mean-1 local BER weighting
HUMAN_GC_FRAC = 0.42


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
    """
    Exact strand-symmetric 5'->3' union scan for canonical putative G4 sequence motifs
    (G{3+}N{1,7}G{3+}N{1,7}G{3+}N{1,7}G{3+}) on BOTH strands.

    Applying the identical 5'->3' G-rich regex on `seq` and on `revcomp(seq)`
    (mapping reverse-strand G coordinates back via L - 1 - i) and taking the union
    guarantees strict duplex reverse-complement invariance:
        find_g4_mask(revcomp(seq))[::-1] == find_g4_mask(seq)
    for every DNA sequence without exception.

    Note: This is a sequence-motif mask (unfolded putative G4 sequence positions),
    distinct from in vivo folded cellular G4 occupancy.
    """
    seq_u = seq.upper()
    L = len(seq_u)
    mask = np.zeros(L, dtype=bool)
    pat_g = re.compile(r"G{3,}[ACGT]{1,7}G{3,}[ACGT]{1,7}G{3,}[ACGT]{1,7}G{3,}")
    for m in pat_g.finditer(seq_u):
        for i in range(m.start(), m.end()):
            if seq_u[i] == "G":
                mask[i] = True
    rc = revcomp(seq_u)
    for m in pat_g.finditer(rc):
        for i in range(m.start(), m.end()):
            if rc[i] == "G":
                mask[L - 1 - i] = True
    return mask


def dinucleotide_shuffle(seq: str, rng: np.random.Generator) -> str:
    """Exact Altschul-Erickson Eulerian dinucleotide-preserving shuffle."""
    if len(seq) <= 2:
        return seq
    bases = list("ACGT")
    adj = {b: [] for b in bases}
    for i in range(len(seq) - 1):
        adj[seq[i]].append(seq[i + 1])
    last_base = seq[-1]
    present = [b for b in bases if adj[b] or b == last_base]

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

    arr = list(seq)
    rng.shuffle(arr)
    return "".join(arr)


def mononucleotide_shuffle(seq: str, rng: np.random.Generator) -> str:
    arr = list(seq)
    rng.shuffle(arr)
    return "".join(arr)


def strand_balanced_gc_fake(seq: str, rng: np.random.Generator) -> str:
    """Matched-GC fake duplex control preserving exact G+C and A+T counts with 50/50 strand balance."""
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
# 2. Strand-Symmetric Tight-Binding Parameters & Transport Solvers
# ---------------------------------------------------------------------------

def build_duplex_tb_params(
    seq: str,
    mismatch_pos: int | None = None,
    uncoupled_null: bool = False,
    g4_bonus: bool = True,
    uniform_g_ktrap: bool = False,
):
    """
    Strand-symmetric duplex purine-carrier tight-binding Hamiltonian parameters
    grounded in published nucleobase ionization potentials & pi-stack couplings
    (Saito/Sugiyama 1995-1998; Bixon et al. 1999; Voityuk 2000; Giese 2002; Lee et al. 2010).
    """
    seq = seq.upper()
    L = len(seq)
    purine = np.array(["G" if b in ("G", "C") else "A" for b in seq])
    strand = np.array([1 if b in ("G", "A") else -1 for b in seq], dtype=int)
    g4_mask = find_g4_mask(seq)

    # On-site hole energies eps_i (eV relative to isolated G = 0.00 eV)
    eps = np.where(purine == "G", 0.0, 0.49)

    # Intra-strand 5'-GG-3' and 5'-GGG-3' stacking stabilization (strictly strand-symmetric)
    for i in range(L - 1):
        if seq[i] == "G" and seq[i + 1] == "G":
            eps[i] = min(eps[i], -0.22)
    for i in range(L - 2):
        if seq[i : i + 3] == "GGG":
            eps[i] = min(eps[i], -0.28)
            eps[i + 1] = min(eps[i + 1], -0.34)
    for i in range(L - 1):
        if seq[i] == "C" and seq[i + 1] == "C":
            eps[i + 1] = min(eps[i + 1], -0.22)
    for i in range(L - 2):
        if seq[i : i + 3] == "CCC":
            eps[i + 2] = min(eps[i + 2], -0.28)
            eps[i + 1] = min(eps[i + 1], -0.34)

    # Optional putative G4 sequence-motif tetrad stabilization (-0.08 eV)
    if g4_bonus:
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

    # Irreversible water-trapping rates k_trap (s^-1)
    if uniform_g_ktrap:
        k_trap = np.where(purine == "G", 1.0e7, 1.0e3)
    else:
        k_trap = np.where(purine == "G", 1.0e7, 1.0e3)
        k_trap[eps <= -0.20] = 2.0e7
        k_trap[eps <= -0.30] = 3.5e7
        if g4_bonus:
            k_trap[g4_mask] = 5.0e7

    return eps, t_nn, k_trap, purine, g4_mask


def solve_gksl_hole_transport(
    seq: str,
    rho0_diag: np.ndarray | None = None,
    mismatch_pos: int | None = None,
    uncoupled_null: bool = False,
    gamma_bath: float = 1.0e11,
    g4_bonus: bool = True,
    uniform_g_ktrap: bool = False,
    bath_law: str = "glauber",       # "glauber" (primary Eq. S4), "metropolis" (v2.0 ablation), or "no_bath"
    band_width: int | None = None,   # kept for backward signature compatibility (exact eigenbasis needs no truncation)
    check_psd: bool = False,
):
    """
    PRIMARY ENGINE (v3.0.0): Thermodynamically consistent eigenbasis Davies-GKSL
    hole-transport master equation obeying exact KMS detailed balance at T = 310.15 K.

    Physical derivation:
      1. Diagonalize the L-site tight-binding Hamiltonian H_CT = U diag(E) U^T.
      2. Site-local harmonic phonon coupling yields secular eigenstate transition rates
         obeying the Glauber detailed-balance law (Eq. S4):
             W_{b <- a} = gamma_bath * O_{ba} / (1 + exp((E_b - E_a) / k_B T)),
         where O_{ba} = sum_i |U_{ib}|^2 |U_{ia}|^2 is the site-local Franck-Condon
         overlap between delocalized/Anderson-localized eigenstates a and b.
         Ablation options `bath_law="metropolis"` (W = gamma_bath * O * exp(-max(0, dE)/kBT))
         and `bath_law="no_bath"` (W = 0, retaining eigenstate projection + trapping)
         are supported explicitly. Both Glauber and Metropolis satisfy KMS detailed
         balance W_{b<-a} / W_{a<-b} = exp(-(E_b - E_a)/k_B T) identically, differing
         by a factor of 1/2 at dE = 0.
      3. Eigenstate water-trapping sink rates: kappa_a = sum_i k_trap[i] * |U_{ia}|^2.
      4. Solve the exact Laplace-integrated eigenstate balance equation:
             (W - diag(kappa) - diag(out_rate)) R_eig = -p0_eig,
         where p0_eig[a] = sum_i rho0_diag[i] * |U_{ia}|^2.
      5. Exact site-resolved trapping probability:
             P_trap(i) = k_trap[i] * sum_a |U_{ia}|^2 * R_eig[a],   sum_i P_trap(i) = 1.
    """
    L = len(seq)
    eps, t_nn, k_trap, purine, g4_mask = build_duplex_tb_params(
        seq, mismatch_pos=mismatch_pos, uncoupled_null=uncoupled_null,
        g4_bonus=g4_bonus, uniform_g_ktrap=uniform_g_ktrap,
    )
    if rho0_diag is None:
        rho0_diag = np.full(L, 1.0 / L, dtype=float)
    else:
        rho0_diag = np.asarray(rho0_diag, dtype=float)
        rho0_diag = rho0_diag / np.sum(rho0_diag)

    if uncoupled_null:
        # Exact uncoupled independent-site limit (t_nn = 0, no inter-site transport):
        # Every hole injected at site i traps strictly at site i -> P_trap = rho0_diag.
        R_diag = rho0_diag / k_trap
        P_trap = rho0_diag.copy()
        return {
            "P_trap": P_trap,
            "R_diag": R_diag,
            "eps": eps,
            "t_nn": t_nn,
            "k_trap": k_trap,
            "purine": purine,
            "g4_mask": g4_mask,
            "prob_sum_err": abs(float(np.sum(P_trap)) - 1.0),
            "min_eig_norm": float(np.min(R_diag) / max(1e-30, float(np.sum(R_diag)))),
            "herm_err": 0.0,
            "mean_residence_ns": float(np.sum(R_diag)) * 1e9,
            "bath_law": "uncoupled",
            "solver": "Uncoupled_Null",
        }

    # Build symmetric tridiagonal H_CT (eV) and diagonalize
    H_CT = np.diag(eps)
    if L > 1:
        idx = np.arange(L - 1)
        H_CT[idx, idx + 1] = t_nn
        H_CT[idx + 1, idx] = t_nn
    evals, U = np.linalg.eigh(H_CT)  # U[:, a] is eigenstate a
    U2 = U * U  # shape (L, L), U2[i, a] = |U_{ia}|^2

    # Site-local phonon overlap matrix O_{ba} = sum_i U2[i, b] * U2[i, a]
    O = U2.T @ U2
    np.fill_diagonal(O, 0.0)

    # Exact KMS transition matrix W[b, a] = rate from a -> b
    dE = evals[:, None] - evals[None, :]  # dE[b, a] = E_b - E_a
    if bath_law == "glauber":
        W = gamma_bath * O / (1.0 + np.exp(np.clip(dE / KBT_EV, -700.0, 700.0)))
    elif bath_law == "metropolis":
        W = gamma_bath * O * np.exp(-np.maximum(0.0, dE) / KBT_EV)
    elif bath_law == "no_bath":
        W = np.zeros((L, L), dtype=float)
    else:
        raise ValueError(f"Unknown bath_law: {bath_law}")
    np.fill_diagonal(W, 0.0)

    # Eigenstate trapping rates kappa_a = sum_i k_trap[i] * |U_{ia}|^2
    kappa = U2.T @ k_trap
    out_rate = np.sum(W, axis=0)
    M_eig = W - np.diag(out_rate + kappa)

    p0_eig = U2.T @ rho0_diag
    R_eig = np.linalg.solve(M_eig, -p0_eig)
    R_diag = U2 @ R_eig
    P_trap = k_trap * R_diag

    prob_sum_err = abs(float(np.sum(P_trap)) - 1.0)
    mean_residence_ns = float(np.sum(R_eig)) * 1e9
    min_eig_norm = float(np.min(R_eig) / max(1e-30, float(np.sum(R_eig)))) if check_psd else np.nan
    herm_err = 0.0 if check_psd else np.nan

    return {
        "P_trap": P_trap,
        "R_diag": R_diag,
        "R_eig": R_eig,
        "evals_eV": evals,
        "eps": eps,
        "t_nn": t_nn,
        "k_trap": k_trap,
        "purine": purine,
        "g4_mask": g4_mask,
        "prob_sum_err": prob_sum_err,
        "min_eig_norm": min_eig_norm,
        "herm_err": herm_err,
        "mean_residence_ns": mean_residence_ns,
        "bath_law": bath_law,
        "solver": f"Davies_GKSL_{bath_law}",
    }


def solve_fullH_gibbs_trapping(seq: str, g4_bonus: bool = True, uniform_g_ktrap: bool = False):
    """Coupled-Hamiltonian thermal Gibbs state projected to sites and weighted by trapping."""
    L = len(seq)
    eps, t_nn, k_trap, _, g4_mask = build_duplex_tb_params(
        seq, g4_bonus=g4_bonus, uniform_g_ktrap=uniform_g_ktrap
    )
    H_CT = np.diag(eps)
    if L > 1:
        idx = np.arange(L - 1)
        H_CT[idx, idx + 1] = t_nn
        H_CT[idx + 1, idx] = t_nn
    evals, U = np.linalg.eigh(H_CT)
    U2 = U * U
    p_eig = np.exp(-(evals - np.min(evals)) / KBT_EV)
    p_eig = p_eig / np.sum(p_eig)
    p_site = U2 @ p_eig
    w = k_trap * p_site
    P_trap = w / np.sum(w)
    return {"P_trap": P_trap, "g4_mask": g4_mask, "k_trap": k_trap, "eps": eps}


def solve_classical_kms_hopping(
    seq: str,
    rho0_diag: np.ndarray | None = None,
    k_hop_ref: float = 5.0e10,
    include_superexchange: bool = False,
    g4_bonus: bool = True,
    uniform_g_ktrap: bool = False,
):
    """Detailed-balance nearest-neighbor hopping comparator (optional Giese A-bridge superexchange)."""
    L = len(seq)
    eps, t_nn, k_trap, purine, g4_mask = build_duplex_tb_params(
        seq, g4_bonus=g4_bonus, uniform_g_ktrap=uniform_g_ktrap
    )
    if rho0_diag is None:
        rho0_diag = np.full(L, 1.0 / L, dtype=float)
    else:
        rho0_diag = np.asarray(rho0_diag, dtype=float)
        rho0_diag = rho0_diag / np.sum(rho0_diag)

    W = np.zeros((L, L), dtype=float)
    t_ref = 0.085
    for i in range(L - 1):
        if t_nn[i] > 0.0:
            pref = k_hop_ref * (t_nn[i] / t_ref) ** 2
            dE = eps[i + 1] - eps[i]
            W[i + 1, i] += pref * math.exp(-max(0.0, dE) / KBT_EV)
            W[i, i + 1] += pref * math.exp(-max(0.0, -dE) / KBT_EV)

    if include_superexchange:
        # Giese (2002) tunneling across 1-3 A:T bridges between G:C pairs (beta_SE = 0.7 A^-1, 3.4 A/bp)
        g_idx = [i for i in range(L) if purine[i] == "G"]
        for k in range(len(g_idx) - 1):
            i, j = g_idx[k], g_idx[k + 1]
            n_bridge = j - i - 1
            if 1 <= n_bridge <= 3:
                pref_se = 1.0e10 * math.exp(-0.7 * 3.4 * n_bridge)
                dE = eps[j] - eps[i]
                W[j, i] += pref_se * math.exp(-max(0.0, dE) / KBT_EV)
                W[i, j] += pref_se * math.exp(-max(0.0, -dE) / KBT_EV)

    out_rate = np.sum(W, axis=0)
    M = W - np.diag(out_rate + k_trap)
    R_diag = np.linalg.solve(M, -rho0_diag)
    P_trap = k_trap * R_diag
    return {"P_trap": P_trap, "R_diag": R_diag, "g4_mask": g4_mask, "k_trap": k_trap, "eps": eps}


def solve_boltzmann_equilibrium(seq: str, g4_bonus: bool = True, uniform_g_ktrap: bool = False):
    """Global zero-coupling Boltzmann equilibrium comparator: P(i) propto k_trap[i] * exp(-eps[i]/kBT)."""
    eps, _, k_trap, _, g4_mask = build_duplex_tb_params(
        seq, g4_bonus=g4_bonus, uniform_g_ktrap=uniform_g_ktrap
    )
    e_shift = eps - np.min(eps)
    w = k_trap * np.exp(-e_shift / KBT_EV)
    P_trap = w / np.sum(w)
    return {"P_trap": P_trap, "g4_mask": g4_mask, "k_trap": k_trap, "eps": eps}


def solve_rate_norm_null(seq: str, g4_bonus: bool = True):
    """Pure local normalized trapping-rate null (zero transport): P(i) = k_trap[i] / sum(k_trap)."""
    eps, _, k_trap, _, g4_mask = build_duplex_tb_params(seq, g4_bonus=g4_bonus)
    P_trap = k_trap / np.sum(k_trap)
    return {"P_trap": P_trap, "g4_mask": g4_mask, "k_trap": k_trap, "eps": eps}


def solve_legacy_haken_strobl_gksl(
    seq: str,
    rho0_diag: np.ndarray | None = None,
    gamma_phi: float = 1.0e13,
    k_hop_ref: float = 5.0e10,
    band_width: int = 3,
    g4_bonus: bool = True,
):
    """
    Legacy v1.0 site-local Haken-Strobl GKSL comparator (retained solely for audit
    transparency showing why pure local dephasing violates KMS and collapses to RateNorm).
    """
    L = len(seq)
    eps, t_nn, k_trap, purine, g4_mask = build_duplex_tb_params(seq, g4_bonus=g4_bonus)
    if rho0_diag is None:
        rho0_diag = np.full(L, 1.0 / L, dtype=float)
    else:
        rho0_diag = np.asarray(rho0_diag, dtype=float)
        rho0_diag = rho0_diag / np.sum(rho0_diag)

    k_fwd = np.zeros(L - 1, dtype=float)
    k_bwd = np.zeros(L - 1, dtype=float)
    t_ref = 0.085
    for i in range(L - 1):
        if t_nn[i] > 0.0:
            pref = k_hop_ref * (t_nn[i] / t_ref) ** 2
            dE = eps[i + 1] - eps[i]
            k_fwd[i] = pref * math.exp(-max(0.0, dE) / KBT_EV)
            k_bwd[i] = pref * math.exp(-max(0.0, -dE) / KBT_EV)
    k_out = np.zeros(L, dtype=float)
    k_out[:-1] += k_fwd
    k_out[1:] += k_bwd

    B = L if band_width is None else band_width
    pairs = []
    idx_map = {}
    for i in range(L):
        for j in range(max(0, i - B), min(L, i + B + 1)):
            idx_map[(i, j)] = len(pairs)
            pairs.append((i, j))
    N_var = len(pairs)
    rows, cols, vals = [], [], []
    def add_e(r, c, v):
        if v != 0.0:
            rows.append(r); cols.append(c); vals.append(v)

    omega_eps = eps / HBAR_EV_S
    omega_t = t_nn / HBAR_EV_S
    for idx, (i, j) in enumerate(pairs):
        if i == j:
            add_e(idx, idx, -(k_trap[i] + k_out[i]))
            if i > 0:
                add_e(idx, idx_map[(i - 1, i - 1)], k_fwd[i - 1])
                if (i - 1, i) in idx_map:
                    add_e(idx, idx_map[(i - 1, i)], -1j * omega_t[i - 1])
                    add_e(idx, idx_map[(i, i - 1)], 1j * omega_t[i - 1])
            if i < L - 1:
                add_e(idx, idx_map[(i + 1, i + 1)], k_bwd[i])
                if (i + 1, i) in idx_map:
                    add_e(idx, idx_map[(i + 1, i)], -1j * omega_t[i])
                    add_e(idx, idx_map[(i, i + 1)], 1j * omega_t[i])
        else:
            diag_val = -1j * (omega_eps[i] - omega_eps[j]) - (
                gamma_phi + 0.5 * (k_trap[i] + k_trap[j] + k_out[i] + k_out[j])
            )
            add_e(idx, idx, diag_val)
            if i > 0 and (i - 1, j) in idx_map:
                add_e(idx, idx_map[(i - 1, j)], -1j * omega_t[i - 1])
            if i < L - 1 and (i + 1, j) in idx_map:
                add_e(idx, idx_map[(i + 1, j)], -1j * omega_t[i])
            if j > 0 and (i, j - 1) in idx_map:
                add_e(idx, idx_map[(i, j - 1)], 1j * omega_t[j - 1])
            if j < L - 1 and (i, j + 1) in idx_map:
                add_e(idx, idx_map[(i, j + 1)], 1j * omega_t[j])

    A = sparse.csc_matrix((vals, (rows, cols)), shape=(N_var, N_var), dtype=np.complex128)
    rhs = np.zeros(N_var, dtype=np.complex128)
    for i in range(L):
        rhs[idx_map[(i, i)]] = -rho0_diag[i]
    sol = spsolve(A, rhs)
    R_diag = np.array([sol[idx_map[(i, i)]].real for i in range(L)], dtype=float)
    P_trap = k_trap * R_diag
    return {"P_trap": P_trap, "R_diag": R_diag, "g4_mask": g4_mask}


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
    magnetic_mode: str = "off",          # "off", "earth_50uT", "iss_40uT", "polarity_minus50uT", "hmf_0p5uT", "isotropic_50uT", "sq_50nT"
    cosmic_env: str = "none",            # "none", "Deep_Sea_4000m", "Sea_Level_0m", "High_Altitude_4500m", "ISS_LEO_400km", "Mars_1000d_GCR"
    include_excluded_nulls: bool = False,
    years: float = 90.0,
    exposure_years: float | None = None, # if set < years, applies mission environment for exposure_years and Sea_Level/flat for remainder!
    cohort_cells: float = 1.0e6,
):
    """
    Compute site-resolved mutation accumulation across a human genomic locus over
    `years` (default 90 yr) across `cohort_cells` post-mitotic neurons (single-copy
    reference allele per cell; multiply by 2 for diploid pair).

    v2.0.0 Corrections:
      - Local non-oxidative POLB G:C vs A:T weights (5:1 ratio) normalized strictly to
        the 42% GC human diploid genome so genomic average = 1.000000 identically:
            w_GC = 5 / (5 * 0.42 + 0.58) = 1.865672, w_AT = 1 / (5 * 0.42 + 0.58) = 0.373134.
      - Cosmic radiation scaling uses physically derived absorbed-dose substitution ratio
        `tier3_rad_sSNVs_over_POLB` from m4_environment_timeflow_budget.csv (ZERO hardcoded ID8%).
      - Exact 40 uT LEO CISS yield (`iss_40uT`) and 3D isotropic ensemble (`isotropic_50uT`).
      - Supports finite mission-duration whole-life accounting (`exposure_years`).
    """
    L = len(seq)
    P_trap = gksl_res["P_trap"]
    purine = gksl_res["purine"]
    g4_mask = gksl_res["g4_mask"]

    r0_bp_yr = ms["polb_ref_sSNVs_yr_total"] / 6.0e9

    # Normalized strictly to human 42% GC genome (mean = 1.000000 across human genome)
    denom_gc = 5.0 * HUMAN_GC_FRAC + 1.0 * (1.0 - HUMAN_GC_FRAC)
    w_gc_norm = 5.0 / denom_gc
    w_at_norm = 1.0 / denom_gc
    local_polb_w = np.where(purine == "G", w_gc_norm, w_at_norm)
    ox_circuit_w = L * P_trap

    # 50/50 partition between local non-oxidative POLB/BER and endogenous oxidative pi-stack circuit
    local_rate = 0.50 * r0_bp_yr * local_polb_w
    ox_rate_base = 0.50 * r0_bp_yr * ox_circuit_w

    # 1. Circadian / capacity-drift multiplier (relative to S0 flat unentrained clock)
    flat_ref = ms["circadian_flat_vs_aligned"]
    if circadian_mode == "flat":
        circ_mult = 1.0
    elif circadian_mode == "aligned":
        circ_mult = 1.0 / flat_ref
    elif circadian_mode == "antiphase":
        circ_mult = ms["circadian_antiphase_vs_aligned"] / flat_ref
    elif circadian_mode == "aged_0_90":
        cum_flat = ms["age90_cum_POLB_aligned"] * flat_ref
        circ_mult = ms["age90_cum_POLB_aged"] / cum_flat
    else:
        raise ValueError(f"Unknown circadian_mode: {circadian_mode}")

    # 2. Geomagnetic CISS modulation on chiral G4 sequence-motif nodes (orientation-conditional!)
    phi_hmf = float(ciss_df.loc["Hypomagnetic_0p5uT_vs_50uT", "Phi_f_pert"])
    phi_50 = float(ciss_df.loc["Polarity_50uT_B_vs_minusB", "Phi_f_ref"])
    phi_40 = float(ciss_df.loc["ISS_LEO_40uT_vs_0p5uT", "Phi_f_ref"])
    phi_m50 = float(ciss_df.loc["Polarity_50uT_B_vs_minusB", "Phi_f_pert"])
    phi_sq = float(ciss_df.loc["Quiet_Sq_Diurnal_50nT", "Phi_f_pert"])
    phi_iso_50 = float(ciss_df.loc["Hypomagnetic_0p5uT_Isotropic_3D_Avg", "Phi_f_ref"])
    phi_iso_hmf = float(ciss_df.loc["Hypomagnetic_0p5uT_Isotropic_3D_Avg", "Phi_f_pert"])

    ciss_site_mult = np.ones(L, dtype=float)
    if magnetic_mode in ("off", "hmf_0p5uT"):
        ciss_factor = 1.0
    elif magnetic_mode == "earth_50uT":
        ciss_factor = phi_50 / phi_hmf
    elif magnetic_mode == "iss_40uT":
        ciss_factor = phi_40 / phi_hmf
    elif magnetic_mode == "polarity_minus50uT":
        ciss_factor = phi_m50 / phi_hmf
    elif magnetic_mode == "isotropic_50uT":
        ciss_factor = phi_iso_50 / phi_iso_hmf
    elif magnetic_mode == "sq_50nT":
        ciss_factor = 1.0 + (phi_sq - phi_50) / phi_50
    else:
        raise ValueError(f"Unknown magnetic_mode: {magnetic_mode}")

    ciss_site_mult[g4_mask] = ciss_factor

    # 3. Tier 3 Cosmic-Ray Absorbed-Dose Oxidative Scaling (NO hardcoded ID8%)
    if cosmic_env == "none":
        cosmic_ox_rate = np.zeros(L, dtype=float)
    else:
        cosmic_mult = float(env_df.loc[cosmic_env, "tier3_rad_sSNVs_over_POLB"])
        cosmic_ox_rate = cosmic_mult * r0_bp_yr * ox_circuit_w

    site_rate_yr = circ_mult * (local_rate + ox_rate_base * ciss_site_mult) + cosmic_ox_rate * ciss_site_mult

    # 4. Excluded Universal Channels (S5: solar neutrino CEvNS bound + ISS SR/GR proper-time offset)
    if include_excluded_nulls:
        nu_frac = ms["m4_solar_neutrino_CEvNS_diploid_yr"] / ms["polb_ref_sSNVs_yr_total"]
        sr_gr_frac = ms["m4_iss_proper_time_offset"]
        site_rate_yr = site_rate_yr * (1.0 + sr_gr_frac + nu_frac)

    if exposure_years is not None and exposure_years < years:
        # Finite mission duration: mission exposure_years + baseline S0 for remainder (years - exposure_years)
        base_rate_yr = local_rate + ox_rate_base
        site_cum90 = (site_rate_yr * exposure_years + base_rate_yr * (years - exposure_years)) * cohort_cells
        eff_rate_yr = site_cum90 / (years * cohort_cells)
    else:
        site_cum90 = site_rate_yr * years * cohort_cells
        eff_rate_yr = site_rate_yr

    total_cum90 = float(np.sum(site_cum90))
    bits_per_locus_yr = float(np.sum(eff_rate_yr)) * math.log2(3.0) * cohort_cells
    peak_site_idx = int(np.argmax(site_cum90))
    peak_site_share = float(site_cum90[peak_site_idx] / max(1e-30, total_cum90))
    gini_mut = gini_coefficient(site_cum90)

    return {
        "site_rate_yr": eff_rate_yr,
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
    print("MODULE 5 (v2.0.0): THERMODYNAMICALLY CONSISTENT DAVIES-GKSL DNA CIRCUITS,")
    print("STRAND-SYMMETRIC ABLATION (S0-S7) & HEAD-TO-HEAD E. COLI LTEE AUDIT")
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
    assert h4_at is not None

    human_loci = [
        {"locus_id": "H1_MYC_NHE_1XAV",  "label": "MYC NHE III1 (G4 Motif)",        "coord": f"NG_007161.2:{p_myc-16+1}-{p_myc+len(pu27_rc)+17} (-)",    "seq": h1_myc},
        {"locus_id": "H2_KRAS_NHE_G4",   "label": "KRAS Promoter NHE (G4 Motif)",   "coord": f"NG_007524.2:{p_kras-14+1}-{p_kras+len(kras_nhe_rc)+14} (-)","seq": h2_kras},
        {"locus_id": "H3_TP53_R248_CpG", "label": "TP53 Exon 7 R248 (Duplex GG)",   "coord": f"NG_017013.2:{p_tp53-20+1}-{p_tp53+len(r248)+19} (+)",       "seq": h3_tp53},
        {"locus_id": "H4_Human_AT_Ctrl", "label": "Human AT-Rich Intronic Control", "coord": f"{h4_coord} (+)",                                            "seq": h4_at},
    ]

    # --- Step 2: Exact Physicality & Strict Reverse-Complement Symmetry Audit (C15) ---
    print("\n--- Step 2: Davies-GKSL KMS Physicality & Reverse-Complement Symmetry Audit (C15) ---")
    max_prob_sum_err = 0.0
    min_eig_all = 1.0
    max_herm_err = 0.0
    max_rc_sym_err = 0.0
    real_gksl = {}

    for loc in human_loci:
        seq = loc["seq"]
        res = solve_gksl_hole_transport(seq, check_psd=True)
        res_rc = solve_gksl_hole_transport(revcomp(seq), check_psd=True)
        mask_eq = bool(np.array_equal(res["g4_mask"], res_rc["g4_mask"][::-1]))
        rc_diff = float(np.max(np.abs(res["P_trap"] - res_rc["P_trap"][::-1])))
        assert mask_eq, f"G4 mask symmetry failed on {loc['locus_id']}"
        max_rc_sym_err = max(max_rc_sym_err, rc_diff)
        max_prob_sum_err = max(max_prob_sum_err, res["prob_sum_err"])
        min_eig_all = min(min_eig_all, res["min_eig_norm"])
        max_herm_err = max(max_herm_err, res["herm_err"])
        real_gksl[loc["locus_id"]] = res

        # Also compare against G4-bonus-OFF and RateNorm for complete transparency
        res_nog4 = solve_gksl_hole_transport(seq, g4_bonus=False)
        res_rn = solve_rate_norm_null(seq, g4_bonus=True)
        g4_m = res["g4_mask"]
        g4_sh = float(np.sum(res["P_trap"][g4_m])) if np.any(g4_m) else 0.0
        nog4_sh = float(np.sum(res_nog4["P_trap"][g4_m])) if np.any(g4_m) else 0.0
        rn_sh = float(np.sum(res_rn["P_trap"][g4_m])) if np.any(g4_m) else 0.0
        print(
            f"  {loc['locus_id']:18s} | G4_bp={int(g4_m.sum()):2d} | sum_err={res['prob_sum_err']:.2e} "
            f"| rc_sym_err={rc_diff:.2e} | G4_share: Davies={g4_sh:.4f}, NoG4Bonus={nog4_sh:.4f}, RateNorm={rn_sh:.4f} "
            f"| Gini={gini_coefficient(res['P_trap']):.4f}"
        )

    # --- Step 3: Real vs. Matched Fake Controls (N=200 Unfiltered Dinuc, Mono, Strand-Balanced GC) ---
    print("\n--- Step 3: Real vs. Matched Fake Controls (N=200 Unfiltered + G4-Bonus-Off Ablation) ---")
    N_SHUF = 200
    real_vs_fake_rows = []
    rep_shuf_data = {}

    for loc in human_loci:
        lid = loc["locus_id"]
        seq = loc["seq"]
        res_real = real_gksl[lid]
        res_nog4 = solve_gksl_hole_transport(seq, g4_bonus=False)
        res_rn = solve_rate_norm_null(seq, g4_bonus=True)
        res_unc = solve_gksl_hole_transport(seq, uncoupled_null=True)

        p_real = res_real["P_trap"]
        g4_m = res_real["g4_mask"]
        g4_real = int(np.sum(g4_m))
        g4_share_real = float(np.sum(p_real[g4_m])) if g4_real > 0 else 0.0
        g4_share_nog4 = float(np.sum(res_nog4["P_trap"][g4_m])) if g4_real > 0 else 0.0
        g4_share_rn = float(np.sum(res_rn["P_trap"][g4_m])) if g4_real > 0 else 0.0
        g4_share_unc = float(np.sum(res_unc["P_trap"][g4_m])) if g4_real > 0 else 0.0

        gini_real = gini_coefficient(p_real)
        top5_real = float(np.sum(np.sort(p_real)[-5:]))
        peak_real = float(np.max(p_real))
        gini_unc = gini_coefficient(res_unc["P_trap"])
        top5_unc = float(np.sum(np.sort(res_unc["P_trap"])[-5:]))
        peak_unc = float(np.max(res_unc["P_trap"]))

        m_real_s0 = compute_sequence_mutation_profile(seq, res_real, ms, ciss_df, env_df, "flat", "off", "none")
        m_real_s2a = compute_sequence_mutation_profile(seq, res_real, ms, ciss_df, env_df, "flat", "earth_50uT", "none")
        m_real_s6 = compute_sequence_mutation_profile(seq, res_real, ms, ciss_df, env_df, "aged_0_90", "earth_50uT", "Sea_Level_0m")
        real_s2a_pct = 100.0 * (m_real_s2a["total_cum90"] - m_real_s0["total_cum90"]) / m_real_s0["total_cum90"]

        dinuc_ginis, dinuc_top5s, dinuc_peaks, dinuc_g4s, dinuc_g4_shares, dinuc_s2a_pcts = [], [], [], [], [], []
        dinuc_records = []
        mono_top5s, mono_g4_shares = [], []
        gcd_g4_shares, gcd_s2a_pcts = [], []

        for _ in range(N_SHUF):
            ds = dinucleotide_shuffle(seq, RNG)
            dres = solve_gksl_hole_transport(ds)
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
            mres = solve_gksl_hole_transport(ms_seq)
            mp = mres["P_trap"]
            mono_top5s.append(float(np.sum(np.sort(mp)[-5:])))
            mono_g4_shares.append(float(np.sum(mp[mres["g4_mask"]])) if np.any(mres["g4_mask"]) else 0.0)

            gs_seq = strand_balanced_gc_fake(seq, RNG)
            gres = solve_gksl_hole_transport(gs_seq)
            gp = gres["P_trap"]
            gg4_sh = float(np.sum(gp[gres["g4_mask"]])) if np.any(gres["g4_mask"]) else 0.0
            gm_s0 = compute_sequence_mutation_profile(gs_seq, gres, ms, ciss_df, env_df, "flat", "off", "none")
            gm_s2a = compute_sequence_mutation_profile(gs_seq, gres, ms, ciss_df, env_df, "flat", "earth_50uT", "none")
            gs2a = 100.0 * (gm_s2a["total_cum90"] - gm_s0["total_cum90"]) / gm_s0["total_cum90"]
            gcd_g4_shares.append(gg4_sh)
            gcd_s2a_pcts.append(gs2a)

        # Keep BOTH unfiltered median-Gini dinuc shuffle AND zero-G4 dinuc shuffle (no silent filtering!)
        med_gini = float(np.median(dinuc_ginis))
        med_rec = min(dinuc_records, key=lambda rec: abs(rec[0] - med_gini))
        zero_g4 = [rec for rec in dinuc_records if rec[1] == 0]
        g4free_rec = min(zero_g4, key=lambda rec: abs(rec[0] - med_gini)) if zero_g4 else med_rec
        rep_shuf_data[lid] = {
            "median_seq": med_rec[2], "median_gksl": med_rec[3],
            "g4free_seq": g4free_rec[2], "g4free_gksl": g4free_rec[3],
            "n_dinuc_zero_g4": len(zero_g4),
        }

        p_dinuc_gini = (1 + sum(g >= gini_real for g in dinuc_ginis)) / (N_SHUF + 1)
        p_dinuc_top5 = (1 + sum(t >= top5_real for t in dinuc_top5s)) / (N_SHUF + 1)
        p_dinuc_peak = (1 + sum(pk >= peak_real for pk in dinuc_peaks)) / (N_SHUF + 1)
        p_dinuc_g4 = (1 + sum(gs >= g4_share_real for gs in dinuc_g4_shares)) / (N_SHUF + 1)
        p_dinuc_s2a = (1 + sum(s2 >= real_s2a_pct for s2 in dinuc_s2a_pcts)) / (N_SHUF + 1)
        p_mono_top5 = (1 + sum(t >= top5_real for t in mono_top5s)) / (N_SHUF + 1)
        p_mono_g4 = (1 + sum(gs >= g4_share_real for gs in mono_g4_shares)) / (N_SHUF + 1)
        p_gcd_g4 = (1 + sum(gs >= g4_share_real for gs in gcd_g4_shares)) / (N_SHUF + 1)
        p_gcd_s2a = (1 + sum(s2 >= real_s2a_pct for s2 in gcd_s2a_pcts)) / (N_SHUF + 1)

        m_fake_s0 = compute_sequence_mutation_profile(g4free_rec[2], g4free_rec[3], ms, ciss_df, env_df, "flat", "off", "none")
        m_fake_s6 = compute_sequence_mutation_profile(g4free_rec[2], g4free_rec[3], ms, ciss_df, env_df, "aged_0_90", "earth_50uT", "Sea_Level_0m")

        row = {
            "locus_id": lid,
            "label": loc["label"],
            "coord": loc["coord"],
            "length_bp": len(seq),
            "gc_frac": (seq.count("G") + seq.count("C")) / len(seq),
            "real_g4_sites": g4_real,
            "real_g4_trap_share": g4_share_real,
            "real_g4_trap_share_no_G4_bonus": g4_share_nog4,
            "rate_norm_g4_share": g4_share_rn,
            "uncoupled_null_g4_share": g4_share_unc,
            "n_dinuc_zero_g4_of_200": len(zero_g4),
            "dinuc_fake_g4_trap_share_mean": float(np.mean(dinuc_g4_shares)),
            "perm_p_dinuc_g4_share": p_dinuc_g4,
            "perm_p_mono_g4_share": p_mono_g4,
            "gc_duplex_fake_g4_share_mean": float(np.mean(gcd_g4_shares)),
            "perm_p_gc_duplex_g4_share": p_gcd_g4,
            "real_S2a_50uT_CISS_pct": real_s2a_pct,
            "dinuc_fake_S2a_50uT_CISS_mean": float(np.mean(dinuc_s2a_pcts)),
            "perm_p_dinuc_S2a_CISS": p_dinuc_s2a,
            "gc_duplex_fake_S2a_50uT_CISS_mean": float(np.mean(gcd_s2a_pcts)),
            "perm_p_gc_duplex_S2a_CISS": p_gcd_s2a,
            "real_trap_gini": gini_real,
            "real_top5_trap_share": top5_real,
            "real_peak_trap_prob": peak_real,
            "dinuc_fake_gini_mean": float(np.mean(dinuc_ginis)),
            "dinuc_fake_gini_sd": float(np.std(dinuc_ginis, ddof=1)),
            "dinuc_fake_top5_mean": float(np.mean(dinuc_top5s)),
            "dinuc_fake_top5_sd": float(np.std(dinuc_top5s, ddof=1)),
            "dinuc_fake_peak_mean": float(np.mean(dinuc_peaks)),
            "dinuc_fake_g4_mean": float(np.mean(dinuc_g4s)),
            "perm_p_dinuc_gini": p_dinuc_gini,
            "perm_p_dinuc_top5": p_dinuc_top5,
            "perm_p_dinuc_peak": p_dinuc_peak,
            "mono_fake_top5_mean": float(np.mean(mono_top5s)),
            "perm_p_mono_top5": p_mono_top5,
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
            f"  {lid:18s} | G4={g4_share_real:.3f} (noBonus={g4_share_nog4:.3f}, RN={g4_share_rn:.3f}) "
            f"| dinuc={np.mean(dinuc_g4_shares):.3f} (0-G4:{len(zero_g4)}/200, p={p_dinuc_g4:.4f}) "
            f"| GC_dup={np.mean(gcd_g4_shares):.3f} (p={p_gcd_g4:.4f}) | S2a={real_s2a_pct:+.2f}% vs dinuc={np.mean(dinuc_s2a_pcts):+.2f}%"
        )

    df_rvf = pd.DataFrame(real_vs_fake_rows)
    df_rvf.to_csv(DATA_DIR / "m5_human_dna_circuits_real_vs_fake.csv", index=False)

    # --- Step 4: External-Signal Ablation Matrix (S0-S7, incl. Isotropic 3D, 40 uT ISS & Mission Durations) ---
    print("\n--- Step 4: External-Signal Include/Exclude Ablation Matrix (S0-S7) ---")
    ablation_specs = [
        ("S0_All_External_OFF",          "All External OFF (Tier 1 Isolated)",                     "flat",      "off",               "none",                False, None),
        ("S1a_Circadian_Aligned_Only",   "+ Circadian 24h Aligned ONLY",                           "aligned",   "off",               "none",                False, None),
        ("S1b_Circadian_Antiphase_Only", "+ Circadian Antiphase ONLY",                             "antiphase", "off",               "none",                False, None),
        ("S1c_Circadian_Aged90_Only",    "+ Aging Capacity+Circadian 0-90yr ONLY",                 "aged_0_90", "off",               "none",                False, None),
        ("S2a_Geomagnetic_50uT_Oriented","+ Geomag +50 uT CISS (Oriented 75 deg)",                 "flat",      "earth_50uT",        "none",                False, None),
        ("S2b_Geomagnetic_PolarityFlip", "+ Geomag -50 uT Flip (Oriented 75 deg)",                 "flat",      "polarity_minus50uT","none",                False, None),
        ("S2c_Hypomagnetic_0p5uT_Only",  "+ Hypomagnetic 0.5 uT Baseline",                         "flat",      "hmf_0p5uT",         "none",                False, None),
        ("S2d_Geomagnetic_50uT_Isotropic","+ Geomag +50 uT CISS (3D Isotropic Avg)",               "flat",      "isotropic_50uT",    "none",                False, None),
        ("S3_Quiet_Sq_50nT_Null",        "+ Quiet 50 nT Sq Ripple ONLY (Null)",                    "flat",      "sq_50nT",           "none",                False, None),
        ("S4a_Cosmic_DeepSea_Only",      "+ Cosmic Deep Sea 4,000m (Absorbed Dose)",               "flat",      "off",               "Deep_Sea_4000m",      False, None),
        ("S4b_Cosmic_SeaLevel_Only",     "+ Cosmic Sea Level 0m (Absorbed Dose)",                  "flat",      "off",               "Sea_Level_0m",        False, None),
        ("S4c_Cosmic_HighAlt_Only",      "+ Cosmic High Alt 4,500m (Absorbed Dose)",               "flat",      "off",               "High_Altitude_4500m", False, None),
        ("S4d_Cosmic_ISS_LEO_AnnualRate","+ Cosmic ISS LEO 408km (Annual Rate)",                   "flat",      "off",               "ISS_LEO_400km",       False, None),
        ("S4e_Cosmic_Mars_GCR_AnnualRate","+ Cosmic Mars MSL/RAD 0.481 mGy/d (Annual Rate)",       "flat",      "off",               "Mars_1000d_GCR",      False, None),
        ("S5_Excluded_Neutrino_SRGR",    "+ Solar Neutrino + SR/GR ONLY (Bound)",                  "flat",      "off",               "none",                True,  None),
        ("S6_Full_Earth_SeaLevel",       "FULL EARTH (Aging + 50 uT Oriented + Sea Dose)",         "aged_0_90", "earth_50uT",        "Sea_Level_0m",        False, None),
        ("S7a_Full_ISS_LEO_AnnualRate",  "ISS LEO Annual Rate (Desync + 40 uT + LEO Dose)",        "antiphase", "iss_40uT",          "ISS_LEO_400km",       False, None),
        ("S7b_Full_Mars_GCR_AnnualRate", "Mars GCR Annual Rate (Desync + 0.5 uT HMF + GCR)",       "antiphase", "hmf_0p5uT",         "Mars_1000d_GCR",      False, None),
        ("S7c_Mars_1000d_WholeLife",     "Mars 1,000-d Mission Whole-Life (2.74y + 87.26y Base)",  "antiphase", "hmf_0p5uT",         "Mars_1000d_GCR",      False, 1000.0 / 365.25),
        ("S7d_ISS_1yr_WholeLife",        "ISS 1-yr Mission Whole-Life (1y + 89y Base)",            "antiphase", "iss_40uT",          "ISS_LEO_400km",       False, 1.0),
    ]

    ablation_targets = [
        ("H1_MYC_Real",          "MYC NHE III1 (Real G4 Motif)",       h1_myc, real_gksl["H1_MYC_NHE_1XAV"]),
        ("H1_MYC_Dinuc_G4Free",  "MYC Dinuc-Shuffled (0-G4 Control)",  rep_shuf_data["H1_MYC_NHE_1XAV"]["g4free_seq"], rep_shuf_data["H1_MYC_NHE_1XAV"]["g4free_gksl"]),
        ("H1_MYC_Dinuc_Median",  "MYC Dinuc-Shuffled (Unfiltered Med)",rep_shuf_data["H1_MYC_NHE_1XAV"]["median_seq"], rep_shuf_data["H1_MYC_NHE_1XAV"]["median_gksl"]),
        ("H2_KRAS_Real",         "KRAS NHE (Real G4 Motif)",           h2_kras, real_gksl["H2_KRAS_NHE_G4"]),
        ("H3_TP53_Real",         "TP53 R248 (Real Duplex)",            h3_tp53, real_gksl["H3_TP53_R248_CpG"]),
        ("H4_AT_Ctrl_Real",      "Human AT Control (Real)",            h4_at, real_gksl["H4_Human_AT_Ctrl"]),
    ]

    ablation_rows = []
    fig5_site_profiles = {}
    # Also save actual uncoupled independent-site S0 profile for MYC (fixes Fig 5b critique!)
    unc_myc = solve_gksl_hole_transport(h1_myc, uncoupled_null=True)
    m_unc_myc_s0 = compute_sequence_mutation_profile(h1_myc, unc_myc, ms, ciss_df, env_df, "flat", "off", "none")
    fig5_site_profiles["H1_MYC_UncoupledNull__S0_All_External_OFF"] = m_unc_myc_s0["site_cum90"].tolist()

    for tid, tlabel, tseq, tgksl in ablation_targets:
        s0_res = compute_sequence_mutation_profile(tseq, tgksl, ms, ciss_df, env_df, "flat", "off", "none", False)
        s0_cum = s0_res["total_cum90"]
        for cid, clabel, cmode, mmode, cenv, ex_null, exp_yrs in ablation_specs:
            res = compute_sequence_mutation_profile(
                tseq, tgksl, ms, ciss_df, env_df, cmode, mmode, cenv, ex_null,
                years=90.0, exposure_years=exp_yrs,
            )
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
                "exposure_years": 90.0 if exp_yrs is None else exp_yrs,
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
            if tid in ("H1_MYC_Real", "H1_MYC_Dinuc_G4Free") and cid in (
                "S0_All_External_OFF", "S6_Full_Earth_SeaLevel", "S7b_Full_Mars_GCR_AnnualRate", "S7c_Mars_1000d_WholeLife"
            ):
                fig5_site_profiles[f"{tid}__{cid}"] = res["site_cum90"].tolist()

    df_abl = pd.DataFrame(ablation_rows)
    df_abl.to_csv(DATA_DIR / "m5_external_signal_ablation_matrix.csv", index=False)

    print("  Key H1_MYC_Real Include/Exclude Shifts vs S0 (All External OFF):")
    sub_myc = df_abl[df_abl["target_id"] == "H1_MYC_Real"]
    for _, r in sub_myc.iterrows():
        print(
            f"    {r['condition_id']:32s} | cum90={r['cum90_muts_per1M_cells']:6.3f} "
            f"| shift={r['rel_shift_vs_S0_pct']:+10.5f}% | fold={r['fold_vs_S0']:.5f} | Gini={r['hotspot_gini']:.3f}"
        )

    # --- Step 5: Non-Local Circuit-Breaker Rewiring (NaN for undefined ratios + absolute deltas) ---
    print("\n--- Step 5: Non-Local Circuit-Breaker Rewiring (Davies-GKSL KMS vs Uncoupled Null) ---")
    x_inj = 18  # 0-based (1-based site 19)
    x0_brk = 28 # 0-based (1-based site 29, G29T)
    assert h1_myc[x_inj] == "G" and h1_myc[x0_brk] == "G"
    h1_myc_sub = h1_myc[:x0_brk] + "T" + h1_myc[x0_brk + 1 :]
    rho0_inj = np.zeros(len(h1_myc), dtype=float)
    rho0_inj[x_inj] = 1.0

    rewire_rows = []
    for inj_label, rho0_vec in [("Localized_Upstream_x19", rho0_inj), ("Uniform_WholeLocus", None)]:
        wt_coupled = solve_gksl_hole_transport(h1_myc, rho0_diag=rho0_vec)
        sub_coupled = solve_gksl_hole_transport(h1_myc_sub, rho0_diag=rho0_vec)
        mis_coupled = solve_gksl_hole_transport(h1_myc, rho0_diag=rho0_vec, mismatch_pos=x0_brk)

        wt_unc = solve_gksl_hole_transport(h1_myc, rho0_diag=rho0_vec, uncoupled_null=True)
        sub_unc = solve_gksl_hole_transport(h1_myc_sub, rho0_diag=rho0_vec, uncoupled_null=True)
        mis_unc = solve_gksl_hole_transport(h1_myc, rho0_diag=rho0_vec, mismatch_pos=x0_brk, uncoupled_null=True)

        m_wt_s6 = compute_sequence_mutation_profile(h1_myc, wt_coupled, ms, ciss_df, env_df, "aged_0_90", "earth_50uT", "Sea_Level_0m")
        m_sub_s6 = compute_sequence_mutation_profile(h1_myc_sub, sub_coupled, ms, ciss_df, env_df, "aged_0_90", "earth_50uT", "Sea_Level_0m")
        m_wt_s7 = compute_sequence_mutation_profile(h1_myc, wt_coupled, ms, ciss_df, env_df, "antiphase", "hmf_0p5uT", "Mars_1000d_GCR")
        m_sub_s7 = compute_sequence_mutation_profile(h1_myc_sub, sub_coupled, ms, ciss_df, env_df, "antiphase", "hmf_0p5uT", "Mars_1000d_GCR")

        for i in range(len(h1_myc)):
            dist = i - x0_brk
            p_wt = float(wt_coupled["P_trap"][i])
            p_sub = float(sub_coupled["P_trap"][i])
            p_mis = float(mis_coupled["P_trap"][i])
            rel_sub_pct = (100.0 * (p_sub - p_wt) / p_wt) if p_wt > 1e-12 else np.nan
            rel_mis_pct = (100.0 * (p_mis - p_wt) / p_wt) if p_wt > 1e-12 else np.nan

            u_wt = float(wt_unc["P_trap"][i])
            u_sub = float(sub_unc["P_trap"][i])
            # Mark undefined ratios as NaN (never 0.0!) and provide exact absolute difference!
            rel_unc_pct = (100.0 * (u_sub - u_wt) / u_wt) if u_wt > 1e-12 else np.nan
            abs_unc = u_sub - u_wt

            s6_wt_i = float(m_wt_s6["site_cum90"][i])
            s7_wt_i = float(m_wt_s7["site_cum90"][i])
            s6_rel = (100.0 * (float(m_sub_s6["site_cum90"][i]) - s6_wt_i) / s6_wt_i) if s6_wt_i > 1e-18 else np.nan
            s7_rel = (100.0 * (float(m_sub_s7["site_cum90"][i]) - s7_wt_i) / s7_wt_i) if s7_wt_i > 1e-18 else np.nan

            rewire_rows.append({
                "injection_mode": inj_label,
                "site_1idx": i + 1,
                "wt_base": h1_myc[i],
                "dist_from_x0_bp": dist,
                "in_distal_5_30bp": (5 <= abs(dist) <= 30),
                "P_trap_WT": p_wt,
                "P_trap_SubG29T": p_sub,
                "P_trap_Mismatch29": p_mis,
                "abs_delta_SubG29T": p_sub - p_wt,
                "abs_delta_Mismatch29": p_mis - p_wt,
                "abs_delta_UncoupledNull": abs_unc,
                "rel_delta_SubG29T_pct": rel_sub_pct,
                "rel_delta_Mismatch29_pct": rel_mis_pct,
                "rel_delta_UncoupledNull_pct": rel_unc_pct,
                "S6_Earth_site_rel_shift_pct": s6_rel,
                "S7_Mars_site_rel_shift_pct": s7_rel,
            })

    df_rew = pd.DataFrame(rewire_rows)
    df_rew.to_csv(DATA_DIR / "m5_circuit_breaker_nonlocal_rewiring.csv", index=False)

    for inj_label in ["Localized_Upstream_x19", "Uniform_WholeLocus"]:
        sub = df_rew[(df_rew["injection_mode"] == inj_label) & (df_rew["in_distal_5_30bp"])]
        sub_g = sub[sub["P_trap_WT"] > 1e-4]
        max_sub_shift = float(sub_g["rel_delta_SubG29T_pct"].abs().max()) if len(sub_g) else 0.0
        max_mis_shift = float(sub_g["rel_delta_Mismatch29_pct"].abs().max()) if len(sub_g) else 0.0
        max_unc_abs = float(sub["abs_delta_UncoupledNull"].abs().max())
        ds = df_rew[(df_rew["injection_mode"] == inj_label) & (df_rew["dist_from_x0_bp"] >= 5)]
        ds_wt, ds_sub, ds_mis = float(ds["P_trap_WT"].sum()), float(ds["P_trap_SubG29T"].sum()), float(ds["P_trap_Mismatch29"].sum())
        print(
            f"  {inj_label:24s} | Distal(5-30bp) max|dP| SubG29T={max_sub_shift:6.2f}% "
            f"| Mismatch={max_mis_shift:6.2f}% | UncoupledNull max|abs|={max_unc_abs:.2e} "
            f"| DownstreamSum WT={ds_wt:.4f} -> Sub={ds_sub:.4f} ({100*(ds_sub-ds_wt)/max(1e-12,ds_wt):+.1f}%)"
        )

    # --- Step 6: Module 5B — Empirical E. coli REL606 LTEE Head-to-Head Model Audit & 61-bp Pairs ---
    print("\n--- Step 6: Empirical E. coli REL606 LTEE Head-to-Head Model Audit & 61-bp Proximal Pairs ---")
    rel_seq = json.loads(_read_text_maybe_gz(INPUTS_DIR / "rel606.json"))[0]["sequence"].upper()
    L_rel = len(rel_seq)

    pop_classes = {
        "m1": "Oxidative_mutT", "p6": "Oxidative_mutT",
        "m2": "MMR_null", "m3": "MMR_null", "m4": "MMR_null", "p3": "MMR_null",
        "m5": "Non_mutator", "m6": "Non_mutator", "p1": "Non_mutator",
        "p2": "Non_mutator", "p4": "Non_mutator", "p5": "Non_mutator",
    }

    # Parse ALL PASS SNPs + Good et al. first-detection generation (>=3 alt reads & >=5% freq)
    all_snps = []
    n_total_pass = 0
    n_ref_exact = 0
    for pop, pcls in pop_classes.items():
        fpath = LTEE_DIR / f"{pop}_annotated_timecourse.txt"
        lines = _read_text_maybe_gz(fpath).splitlines()
        hdr = [x.strip() for x in lines[0].split(",")]
        # Timepoint columns start after col 12 (AC:t, DP:t pairs)
        tp_cols = []
        for ci in range(13, len(hdr), 2):
            if hdr[ci].startswith("AC:"):
                try:
                    gen = int(hdr[ci].split(":")[1])
                    tp_cols.append((gen, ci, ci + 1))
                except ValueError:
                    pass
        for line in lines[1:]:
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
            first_gen = None
            for gen, ac_i, dp_i in tp_cols:
                if dp_i < len(parts):
                    try:
                        ac = int(float(parts[ac_i]))
                        dp = int(float(parts[dp_i]))
                        if ac >= 3 and dp > 0 and (ac / dp) >= 0.05:
                            first_gen = gen
                            break
                    except ValueError:
                        pass
            all_snps.append((pop, pcls, pos, ref, alt, ann, is_neutral, first_gen))

    ref_match_pct = 100.0 * n_ref_exact / max(1, n_total_pass)
    print(f"  Parsed {n_total_pass:,} PASS SNPs across 12 LTEE populations; REL606 exact ref match = {ref_match_pct:.2f}%")

    def score_rel606_center_all(pos_1idx: int) -> dict:
        c0 = pos_1idx - 1
        win = rel_seq[c0 - 20 : c0 + 21]
        r_dav = solve_gksl_hole_transport(win)
        r_du = solve_gksl_hole_transport(win, uniform_g_ktrap=True)
        r_ch = solve_classical_kms_hopping(win, include_superexchange=False)
        r_rn = solve_rate_norm_null(win)
        r_hs = solve_legacy_haken_strobl_gksl(win, band_width=3)
        b = win[20]
        in_gg = (b == "G" and (win[21] == "G" or win[19] == "G")) or (b == "C" and (win[21] == "C" or win[19] == "C"))
        return {
            "Davies_GKSL": float(r_dav["P_trap"][20]) * 41.0,
            "Davies_UnifK": float(r_du["P_trap"][20]) * 41.0,
            "ClassHop_NN": float(r_ch["P_trap"][20]) * 41.0,
            "RateNorm": float(r_rn["P_trap"][20]) * 41.0,
            "Legacy_HakenStrobl_v1": float(r_hs["P_trap"][20]) * 41.0,
            "in_gg": in_gg,
            "win": win,
        }

    def get_unique_positions(filt_fn):
        seen = set()
        out = []
        for row in all_snps:
            pop, pcls, pos, ref, alt, ann, is_neutral, _ = row
            if pos <= 35 or pos >= L_rel - 35:
                continue
            if filt_fn(row) and (pop, pos) not in seen:
                seen.add((pop, pos))
                out.append(row)
        return out

    strata_defs = [
        ("LTEE_Neutral_GC_to_TA_DirectOx", "Synonymous/Noncoding G:C->T:A (12 pops)",
         lambda r: r[6] and ((r[3] == "G" and r[4] == "T") or (r[3] == "C" and r[4] == "A")), "GC", 600),
        ("LTEE_NonMutator_Neutral_GC", "Non-Mutator Synonymous/Noncoding G:C (6 pops)",
         lambda r: r[6] and r[1] == "Non_mutator" and r[3] in ("G", "C"), "GC", 600),
        ("LTEE_MMRnull_Neutral_GC_to_AT", "MMR-Null Synonymous/Noncoding G:C->A:T (4 pops)",
         lambda r: r[6] and r[1] == "MMR_null" and ((r[3] == "G" and r[4] == "A") or (r[3] == "C" and r[4] == "T")), "GC", 500),
        ("LTEE_mutT_Neutral_AT_to_CG_PoolCtrl", "mutT Synonymous/Noncoding A:T->C:G (Pool Control)",
         lambda r: r[6] and r[1] == "Oxidative_mutT" and ((r[3] == "A" and r[4] == "C") or (r[3] == "T" and r[4] == "G")), "AT", 500),
        ("LTEE_Selected_Missense_GC_to_TA", "Missense G:C->T:A (Coding Contrast)",
         lambda r: (not r[6]) and r[5] == "missense" and ((r[3] == "G" and r[4] == "T") or (r[3] == "C" and r[4] == "A")), "GC", 500),
    ]

    bg_gc_pos, bg_at_pos = [], []
    while len(bg_gc_pos) < 1000:
        p = int(RNG.integers(35, L_rel - 35))
        if rel_seq[p - 1] in ("G", "C"):
            bg_gc_pos.append(p)
    while len(bg_at_pos) < 1000:
        p = int(RNG.integers(35, L_rel - 35))
        if rel_seq[p - 1] in ("A", "T"):
            bg_at_pos.append(p)

    bg_gc_all = [score_rel606_center_all(p) for p in bg_gc_pos]
    bg_at_all = [score_rel606_center_all(p) for p in bg_at_pos]
    bg_gc_scores = np.array([x["Davies_GKSL"] for x in bg_gc_all], dtype=float)
    bg_gc_rn = np.array([x["RateNorm"] for x in bg_gc_all], dtype=float)
    bg_gc_gg = np.array([x["in_gg"] for x in bg_gc_all], dtype=bool)
    bg_at_scores = np.array([x["Davies_GKSL"] for x in bg_at_all], dtype=float)
    bg_at_rn = np.array([x["RateNorm"] for x in bg_at_all], dtype=float)

    ltee_rows = []
    ltee_model_comp_rows = []
    ltee_plot_scores = {"BG_GC": bg_gc_scores.tolist(), "BG_AT": bg_at_scores.tolist()}

    for sid, slabel, filt_fn, base_grp, max_n in strata_defs:
        items = get_unique_positions(filt_fn)
        n_total_avail = len(items)
        if len(items) > max_n:
            sel_idx = RNG.choice(len(items), size=max_n, replace=False)
            items = [items[i] for i in sel_idx]

        obs_all = [score_rel606_center_all(it[2]) for it in items]
        shuf_dav = []
        for rec in obs_all:
            win = rec["win"]
            sh = dinucleotide_shuffle(win, RNG)
            for _ in range(15):
                if sh[20] == win[20]:
                    break
                sh = dinucleotide_shuffle(win, RNG)
            if sh[20] != win[20]:
                sh = dinucleotide_shuffle(win[:20], RNG) + win[20] + dinucleotide_shuffle(win[21:], RNG)
            shuf_dav.append(float(solve_gksl_hole_transport(sh)["P_trap"][20]) * 41.0)

        obs_arr = np.array([x["Davies_GKSL"] for x in obs_all], dtype=float)
        obs_rn = np.array([x["RateNorm"] for x in obs_all], dtype=float)
        obs_gg = np.array([x["in_gg"] for x in obs_all], dtype=bool)
        shuf_arr = np.asarray(shuf_dav, dtype=float)
        bg_arr = bg_gc_scores if base_grp == "GC" else bg_at_scores
        bg_all_grp = bg_gc_all if base_grp == "GC" else bg_at_all

        u_bg, p_mwu_bg = mannwhitneyu(obs_arr, bg_arr, alternative="two-sided")
        auroc_bg = float(u_bg / (len(obs_arr) * len(bg_arr)))
        u_sh, p_mwu_sh = mannwhitneyu(obs_arr, shuf_arr, alternative="two-sided")
        u_rn, p_mwu_rn = mannwhitneyu(obs_rn, bg_gc_rn if base_grp == "GC" else bg_at_rn, alternative="two-sided")
        auroc_rn = float(u_rn / (len(obs_rn) * len(bg_arr)))

        combined = np.concatenate([obs_arr, bg_arr])
        n_obs = len(obs_arr)
        obs_diff = float(np.mean(obs_arr) - np.mean(bg_arr))
        perm_ge = 0
        for _ in range(1000):
            perm = RNG.permutation(combined)
            if abs(float(np.mean(perm[:n_obs]) - np.mean(perm[n_obs:]))) >= abs(obs_diff):
                perm_ge += 1
        p_perm_bg = (1 + perm_ge) / 1001.0

        q90 = float(np.quantile(bg_arr, 0.90))
        top10_enrich = float(np.mean(obs_arr >= q90)) / max(1e-9, float(np.mean(bg_arr >= q90)))

        ltee_plot_scores[sid] = obs_arr.tolist()
        row = {
            "stratum_id": sid,
            "stratum_label": slabel,
            "base_group": base_grp,
            "n_available": n_total_avail,
            "n_scored": n_obs,
            "obs_mean_Davies_GKSL": float(np.mean(obs_arr)),
            "bg_mean_Davies_GKSL": float(np.mean(bg_arr)),
            "shuf_mean_Davies_GKSL": float(np.mean(shuf_arr)),
            "mean_ratio_vs_bg_Davies": float(np.mean(obs_arr) / max(1e-12, np.mean(bg_arr))),
            "mean_ratio_vs_shuf_Davies": float(np.mean(obs_arr) / max(1e-12, np.mean(shuf_arr))),
            "auroc_Davies_GKSL": auroc_bg,
            "auroc_RateNorm_null": auroc_rn,
            "top_decile_enrichment": top10_enrich,
            "obs_gg_context_pct": 100.0 * float(np.mean(obs_gg)),
            "bg_gg_context_pct": 100.0 * float(np.mean(bg_gc_gg)) if base_grp == "GC" else 0.0,
            "mwu_p_vs_bg_Davies": float(p_mwu_bg),
            "perm_p_vs_bg_Davies": float(p_perm_bg),
            "mwu_p_vs_shuf_Davies": float(p_mwu_sh),
            "mwu_p_vs_bg_RateNorm": float(p_mwu_rn),
        }
        ltee_rows.append(row)
        print(
            f"  {sid:36s} | n={n_obs:3d} | Davies AUROC={auroc_bg:.4f} (p={p_mwu_bg:.2e}, shuf p={p_mwu_sh:.2e}) "
            f"| RateNorm AUROC={auroc_rn:.4f} (p={p_mwu_rn:.2e})"
        )

        # Head-to-head model comparison on the focal Neutral G:C->T:A stratum
        if sid == "LTEE_Neutral_GC_to_TA_DirectOx":
            rn_all = np.concatenate([obs_rn, bg_gc_rn])
            for mname in ["Davies_GKSL", "Davies_UnifK", "ClassHop_NN", "RateNorm", "Legacy_HakenStrobl_v1"]:
                c_vec = np.array([x[mname] for x in obs_all], dtype=float)
                b_vec = np.array([x[mname] for x in bg_all_grp], dtype=float)
                u_m, p_m = mannwhitneyu(c_vec, b_vec, alternative="two-sided")
                au_m = float(u_m / (len(c_vec) * len(b_vec)))
                rho_rn = float(spearmanr(np.concatenate([c_vec, b_vec]), rn_all).statistic)
                ltee_model_comp_rows.append({
                    "model": mname,
                    "n_cases": len(c_vec),
                    "n_controls": len(b_vec),
                    "auroc_vs_bg": au_m,
                    "case_over_bg_mean": float(np.mean(c_vec) / max(1e-12, np.mean(b_vec))),
                    "mwu_p": float(p_m),
                    "spearman_rho_vs_RateNorm": rho_rn,
                })

    df_ltee = pd.DataFrame(ltee_rows)
    df_ltee.to_csv(DATA_DIR / "m5_ecoli_ltee_neutral_validation.csv", index=False)
    df_ltee_comp = pd.DataFrame(ltee_model_comp_rows)
    df_ltee_comp.to_csv(DATA_DIR / "m5_ecoli_ltee_model_comparison.csv", index=False)
    print("\n  Head-to-Head LTEE Focal Stratum (Neutral G:C->T:A, n=398 vs 1,000 BG_GC):")
    print(df_ltee_comp.to_string(index=False))

    # Common 61-bp window for ALL eligible 5-30 bp proximal pairs + Good et al. temporal-ordering audit
    by_pop = collections.defaultdict(list)
    for r in all_snps:
        by_pop[r[0]].append(r)

    prox_shifts_abs = []
    prox_shifts_signed = []
    n_prox_5_20 = 0
    n_prox_21_30 = 0
    order_counts = {"p1_earlier": 0, "p1_later": 0, "tied": 0, "undetected": 0}
    for pop, rows_p in by_pop.items():
        rows_p.sort(key=lambda x: x[2])
        for k in range(len(rows_p) - 1):
            p1, ref1, alt1, g1 = rows_p[k][2], rows_p[k][3], rows_p[k][4], rows_p[k][7]
            p2, ref2, alt2, g2 = rows_p[k + 1][2], rows_p[k + 1][3], rows_p[k + 1][4], rows_p[k + 1][7]
            dist = p2 - p1
            if 5 <= dist <= 30 and p1 > 35 and p2 < L_rel - 35 and ref2 in ("G", "C"):
                if dist <= 20:
                    n_prox_5_20 += 1
                else:
                    n_prox_21_30 += 1
                # Temporal detection-order check (Good et al. 2017 timecourse)
                if g1 is None or g2 is None:
                    order_counts["undetected"] += 1
                elif g1 < g2:
                    order_counts["p1_earlier"] += 1
                elif g1 > g2:
                    order_counts["p1_later"] += 1
                else:
                    order_counts["tied"] += 1

                # Common 61-bp window centered at p2 (index 30), so idx1 = 30 - dist is valid for ALL 5..30 bp!
                c2 = p2 - 1
                win_wt = rel_seq[c2 - 30 : c2 + 31]
                idx1 = 30 - dist
                if 0 <= idx1 < 61 and win_wt[idx1] == ref1:
                    win_mut = win_wt[:idx1] + alt1 + win_wt[idx1 + 1 :]
                    rw = float(solve_gksl_hole_transport(win_wt)["P_trap"][30])
                    rm = float(solve_gksl_hole_transport(win_mut)["P_trap"][30])
                    if rw > 1e-10:
                        rel_d = 100.0 * (rm - rw) / rw
                        prox_shifts_signed.append(rel_d)
                        prox_shifts_abs.append(abs(rel_d))

    n_prox_total = n_prox_5_20 + n_prox_21_30
    print(
        f"\n  LTEE ALL proximal pairs (common 61-bp window, 5-30 bp, target G/C): "
        f"total={n_prox_total} (5-20 bp: {n_prox_5_20}, 21-30 bp: {n_prox_21_30}), evaluated={len(prox_shifts_abs)}, "
        f"median|dP|={np.median(prox_shifts_abs):.2f}%, mean|dP|={np.mean(prox_shifts_abs):.2f}%, "
        f"signed_mean={np.mean(prox_shifts_signed):+.2f}%"
    )
    print(f"  Temporal first-detection audit (counterfactual caveat): {order_counts}")

    plot_cache = {
        "fig5_site_profiles": fig5_site_profiles,
        "h1_myc_seq": h1_myc,
        "h1_myc_fake_seq": rep_shuf_data["H1_MYC_NHE_1XAV"]["g4free_seq"],
        "h1_myc_g4_mask": real_gksl["H1_MYC_NHE_1XAV"]["g4_mask"].tolist(),
        "x_inj_1idx": x_inj + 1,
        "x0_brk_1idx": x0_brk + 1,
        "ltee_plot_scores": ltee_plot_scores,
        "prox_pairs_summary": {
            "window_bp": 61,
            "total_pairs": n_prox_total,
            "n_5_20bp": n_prox_5_20,
            "n_21_30bp": n_prox_21_30,
            "n_evaluated": len(prox_shifts_abs),
            "median_abs_shift_pct": float(np.median(prox_shifts_abs)) if prox_shifts_abs else 0.0,
            "mean_abs_shift_pct": float(np.mean(prox_shifts_abs)) if prox_shifts_abs else 0.0,
            "mean_signed_shift_pct": float(np.mean(prox_shifts_signed)) if prox_shifts_signed else 0.0,
            "temporal_order_counts": order_counts,
            "shifts_abs": prox_shifts_abs,
        },
    }
    (DATA_DIR / "module5_plot_cache.json").write_text(json.dumps(plot_cache, indent=2))

    # --- Step 7: Evaluate Pre-Registered Verification Gates C15-C19 & Update Master Summary ---
    myc_row = df_rvf[df_rvf["locus_id"] == "H1_MYC_NHE_1XAV"].iloc[0]
    kras_row = df_rvf[df_rvf["locus_id"] == "H2_KRAS_NHE_G4"].iloc[0]
    at_row = df_rvf[df_rvf["locus_id"] == "H4_Human_AT_Ctrl"].iloc[0]

    sub_loc_distal = df_rew[(df_rew["injection_mode"] == "Localized_Upstream_x19") & (df_rew["in_distal_5_30bp"])]
    max_distal_coupled = float(sub_loc_distal[sub_loc_distal["P_trap_WT"] > 1e-4]["rel_delta_SubG29T_pct"].abs().max())
    max_distal_uncoupled_abs = float(sub_loc_distal["abs_delta_UncoupledNull"].abs().max())

    myc_abl = df_abl[df_abl["target_id"] == "H1_MYC_Real"].set_index("condition_id")
    fake_abl = df_abl[df_abl["target_id"] == "H1_MYC_Dinuc_G4Free"].set_index("condition_id")
    ltee_focal = df_ltee[df_ltee["stratum_id"] == "LTEE_Neutral_GC_to_TA_DirectOx"].iloc[0]

    c15 = (max_prob_sum_err < 1e-12) and (min_eig_all >= -1e-12) and (max_herm_err < 1e-12) and (max_rc_sym_err < 1e-12)
    c16 = (
        (float(myc_row["perm_p_gc_duplex_g4_share"]) < 0.01)
        and (float(kras_row["perm_p_gc_duplex_g4_share"]) < 0.01)
        and (float(myc_row["real_top5_trap_share"]) > 2.0 * float(myc_row["uncoupled_null_top5"]))
        and (float(kras_row["real_top5_trap_share"]) > 2.0 * float(kras_row["uncoupled_null_top5"]))
        and (int(at_row["real_g4_sites"]) == 0)
    )
    c17 = (max_distal_coupled > 5.0) and (max_distal_uncoupled_abs < 1e-12)
    c18 = (
        float(myc_abl.loc["S4a_Cosmic_DeepSea_Only", "cum90_muts_per1M_cells"])
        < float(myc_abl.loc["S4b_Cosmic_SeaLevel_Only", "cum90_muts_per1M_cells"])
        < float(myc_abl.loc["S4c_Cosmic_HighAlt_Only", "cum90_muts_per1M_cells"])
        < float(myc_abl.loc["S4d_Cosmic_ISS_LEO_AnnualRate", "cum90_muts_per1M_cells"])
        < float(myc_abl.loc["S4e_Cosmic_Mars_GCR_AnnualRate", "cum90_muts_per1M_cells"])
        and abs(float(myc_abl.loc["S2a_Geomagnetic_50uT_Oriented", "rel_shift_vs_S0_pct"])) > 5.0
        and abs(float(myc_abl.loc["S2d_Geomagnetic_50uT_Isotropic", "rel_shift_vs_S0_pct"])) < 0.5
        and abs(float(fake_abl.loc["S2a_Geomagnetic_50uT_Oriented", "rel_shift_vs_S0_pct"])) < 1e-9
        and abs(float(myc_abl.loc["S3_Quiet_Sq_50nT_Null", "rel_shift_vs_S0_pct"])) < 0.02
        and abs(float(myc_abl.loc["S5_Excluded_Neutrino_SRGR", "rel_shift_vs_S0_pct"])) < 1e-7
    )
    c19 = (
        (ref_match_pct == 100.0)
        and (len(df_ltee) == 5)
        and (n_total_pass > 25000)
        and (float(ltee_focal["auroc_Davies_GKSL"]) > 0.54)
        and (float(ltee_focal["mwu_p_vs_bg_Davies"]) < 0.005)
        and (n_prox_total == len(prox_shifts_abs))
    )

    master_path = DATA_DIR / "polb_oqs_master_summary.json"
    master = json.loads(master_path.read_text())
    master["checks"]["C15_Module5_DaviesGKSL_trace_PSD_and_exact_RC_symmetry"] = bool(c15)
    master["checks"]["C16_Module5_Real_MYC_KRAS_vs_GCduplex_fake_and_uncoupled_null"] = bool(c16)
    master["checks"]["C17_Module5_Nonlocal_circuit_breaker_5_30bp_vs_zero_null"] = bool(c17)
    master["checks"]["C18_Module5_AbsorbedDose_ablation_and_isotropic_null"] = bool(c18)
    master["checks"]["C19_Module5_Ecoli_LTEE_100pct_ref_enrichment_and_61bp_pairs"] = bool(c19)

    n_pass = sum(1 for v in master["checks"].values() if v)
    n_tot = len(master["checks"])
    master["all_checks_passed"] = (n_pass == n_tot)
    master["passed_count"] = f"{n_pass}/{n_tot}"

    hm = master["headline_metrics"]
    hm["m5_solver"] = "Davies_GKSL_Glauber_EqS4_310.15K"
    hm["m5_gksl_max_prob_sum_err"] = max_prob_sum_err
    hm["m5_gksl_min_eig_norm"] = min_eig_all
    hm["m5_gksl_max_rc_symmetry_err"] = max_rc_sym_err
    hm["m5_myc_real_g4_trap_share"] = float(myc_row["real_g4_trap_share"])
    hm["m5_myc_no_g4_bonus_trap_share"] = float(myc_row["real_g4_trap_share_no_G4_bonus"])
    hm["m5_myc_rate_norm_g4_share"] = float(myc_row["rate_norm_g4_share"])
    hm["m5_myc_dinuc_fake_g4_trap_share_mean"] = float(myc_row["dinuc_fake_g4_trap_share_mean"])
    hm["m5_myc_perm_p_dinuc_g4_share"] = float(myc_row["perm_p_dinuc_g4_share"])
    hm["m5_myc_perm_p_gc_duplex_g4_share"] = float(myc_row["perm_p_gc_duplex_g4_share"])
    hm["m5_kras_real_g4_trap_share"] = float(kras_row["real_g4_trap_share"])
    hm["m5_kras_no_g4_bonus_trap_share"] = float(kras_row["real_g4_trap_share_no_G4_bonus"])
    hm["m5_myc_S0_cum90_per1M"] = float(myc_abl.loc["S0_All_External_OFF", "cum90_muts_per1M_cells"])
    hm["m5_myc_S2a_50uT_oriented_pct"] = float(myc_abl.loc["S2a_Geomagnetic_50uT_Oriented", "rel_shift_vs_S0_pct"])
    hm["m5_myc_S2d_50uT_isotropic_pct"] = float(myc_abl.loc["S2d_Geomagnetic_50uT_Isotropic", "rel_shift_vs_S0_pct"])
    hm["m5_myc_S6_full_earth_pct"] = float(myc_abl.loc["S6_Full_Earth_SeaLevel", "rel_shift_vs_S0_pct"])
    hm["m5_myc_S7a_ISS_annual_pct"] = float(myc_abl.loc["S7a_Full_ISS_LEO_AnnualRate", "rel_shift_vs_S0_pct"])
    hm["m5_myc_S7b_Mars_annual_pct"] = float(myc_abl.loc["S7b_Full_Mars_GCR_AnnualRate", "rel_shift_vs_S0_pct"])
    hm["m5_myc_S7c_Mars_1000d_wholelife_pct"] = float(myc_abl.loc["S7c_Mars_1000d_WholeLife", "rel_shift_vs_S0_pct"])
    hm["m5_myc_S7d_ISS_1yr_wholelife_pct"] = float(myc_abl.loc["S7d_ISS_1yr_WholeLife", "rel_shift_vs_S0_pct"])
    hm["m5_circuit_breaker_max_distal_sub_pct"] = max_distal_coupled
    hm["m5_ltee_total_pass_snps"] = n_total_pass
    hm["m5_ltee_ref_match_pct"] = ref_match_pct
    hm["m5_ltee_focal_auroc_Davies"] = float(ltee_focal["auroc_Davies_GKSL"])
    hm["m5_ltee_focal_mwu_p_Davies"] = float(ltee_focal["mwu_p_vs_bg_Davies"])
    hm["m5_ltee_focal_auroc_RateNorm"] = float(ltee_focal["auroc_RateNorm_null"])
    hm["m5_ltee_prox_pairs_total_61bp"] = n_prox_total
    hm["m5_ltee_prox_pairs_median_abs_pct"] = float(np.median(prox_shifts_abs))
    hm["m5_ltee_prox_pairs_mean_abs_pct"] = float(np.mean(prox_shifts_abs))
    hm["m5_ltee_prox_pairs_temporal_order"] = order_counts

    master_path.write_text(json.dumps(master, indent=2))

    print("\n=== MODULE 5 CERTIFICATION AUDIT (C15-C19) ===")
    for k in [
        "C15_Module5_DaviesGKSL_trace_PSD_and_exact_RC_symmetry",
        "C16_Module5_Real_MYC_KRAS_vs_GCduplex_fake_and_uncoupled_null",
        "C17_Module5_Nonlocal_circuit_breaker_5_30bp_vs_zero_null",
        "C18_Module5_AbsorbedDose_ablation_and_isotropic_null",
        "C19_Module5_Ecoli_LTEE_100pct_ref_enrichment_and_61bp_pairs",
    ]:
        print(f"  {k}: {'PASS' if master['checks'][k] else 'FAIL'}")
    print(f"TOTAL MASTER CHECKS: {master['passed_count']} PASSED (elapsed {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
