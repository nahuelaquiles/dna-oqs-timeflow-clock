#!/usr/bin/env python3
"""
Module 6 (v3.0.0): Independent Multi-Chromosome Human 8-oxoG-seq Benchmark (GSE272366)
======================================================================================
Zero-refit validation of the synchronized Glauber Eq. S4 Davies-GKSL charge-transport
model against 11 mechanistic, bath-law, equilibrium, local-rate, and oriented sequence
comparators on endogenous single-nucleotide 8-oxoG maps from living human HAP1 cells
(Takhaveev et al., Nature Chemical Biology 2026; GEO GSE272366, GSM8399532-GSM8399534;
GRCh38 chr22 discovery + frozen unseen chr21 and chr20 external validation, MAPQ >= 30).

Key v3.0.0 upgrades:
  1. Synchronized Glauber Eq. S4 transition law (primary) alongside explicit ablations:
     Davies_Metropolis (v2.0), Davies_NoBath, Davies_UnifK, and FullH_Gibbs.
  2. Deterministic floating-point tie tolerance (atol=1e-14, rtol=1e-12) in matched
     concordance, eliminating cross-environment near-tie rank drift in ClassHop_NN.
  3. 5 kb genomic-block bootstrap (10,000 resamples) as primary uncertainty interval,
     reported alongside equal-5kb-region-weighted estimates.
  4. Five matched cohorts including exact G+T-matched controls (`t3gcgt`) drawn from the
     full same-5kb unhit opportunity pool.
  5. Repeat & density stratification (`All`, `GT_Repeat`, `Low_Complexity`,
     `Non_Repetitive`, `Singleton_5kb`, `Singleton_NonRep`).
  6. Overlap-free 1 Mb block 5-fold CV (excluding exact string AND +/-40 bp coordinate
     overlaps across both cases and controls) for Position-Only vs Position+Transport,
     plus frozen chr22-trained cross-chromosome transfer onto unseen chr21 and chr20.
  7. Exact source-to-trap migration distance distribution computed from the Green's
     function (replacing window-cropping approximations).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, wilcoxon
from sklearn.linear_model import LogisticRegression

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = Path(os.environ.get("POLB_OUT_DIR", str(REPO_ROOT))).resolve()
DATA_DIR = OUT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

INPUT_CHR22 = REPO_ROOT / "inputs" / "gse272366_chr22_benchmark.npz"
INPUT_UNSEEN = REPO_ROOT / "inputs" / "gse272366_chr21_chr20_unseen_benchmark.npz"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import run_dna_circuit_and_ltee_module5 as m5

SEED = 20261225
N_BOOT = 10000
CENTER_IDX = 20
BIN_SIZE = 5000
BLOCK_1MB = 1_000_000
TIE_ATOL = 1e-14
TIE_RTOL = 1e-12

MODEL_ORDER = [
    "Davies_GKSL",           # Primary v3.0.0: Glauber Eq. S4
    "Davies_Metropolis",     # v2.0.0 Metropolis bath ablation
    "Davies_NoBath",         # Zero bath jumps (eigenstate projection + trapping only)
    "Davies_UnifK",          # Glauber Eq. S4 with uniform G*C trapping (1e7 s^-1)
    "FullH_Gibbs",           # Coupled-H Gibbs eigenstates projected to sites * k_trap
    "ClassHop_NN",           # Detailed-balance nearest-neighbor hopping
    "ClassHop_SE",           # Detailed-balance NN + Giese A-bridge superexchange
    "Boltzmann_Eq",          # Uncoupled global Boltzmann equilibrium
    "RateNorm",              # Local normalized trapping rate (no transport)
    "Flank_NoGG",            # 11-bp flanking A:T fraction excluding central 3-mer
    "Legacy_HakenStrobl_v1", # Legacy site-local Haken-Strobl (T -> infinity)
    "GT_Strand_Count",       # Exploratory oriented (G+T)/41 strand composition score
]

COHORTS = [
    ("3of3_exact_3mer_same5kb", "3/3 Replicates | Exact 3-mer + Same 5-kb", "t3"),
    ("3of3_exact_3mer_exactGC_same5kb", "3/3 Replicates | Exact 3-mer + Exact GC + Same 5-kb", "t3gc"),
    ("2plus3_exact_3mer_exactGC_same5kb", ">=2/3 Replicates | Exact 3-mer + Exact GC + Same 5-kb", "d3gc"),
    ("3of3_exact_5mer_same5kb", "3/3 Replicates | Exact 5-mer + Same 5-kb", "t5"),
    ("3of3_exact_3mer_exactGC_exactGT_same5kb", "3/3 Replicates | Exact 3-mer + Exact GC + Exact G+T + Same 5-kb", "t3gcgt"),
]


def _precompute_hs_band_layout(L: int = 41, B: int = 3):
    """Precompute exact banded-matrix index arrays for legacy Haken-Strobl GKSL (L=41, B=3)."""
    pairs = []
    idx_map = {}
    for i in range(L):
        for j in range(max(0, i - B), min(L, i + B + 1)):
            idx_map[(i, j)] = len(pairs)
            pairs.append((i, j))
    N_var = len(pairs)
    diag_idx = np.array([idx_map[(i, i)] for i in range(L)], dtype=np.int32)
    off_idx = np.array([k for k, (i, j) in enumerate(pairs) if i != j], dtype=np.int32)
    off_i = np.array([pairs[k][0] for k in off_idx], dtype=np.int32)
    off_j = np.array([pairs[k][1] for k in off_idx], dtype=np.int32)

    # Compute exact upper/lower bandwidths and index tables for all non-diagonal couplings
    u_bw, l_bw = 0, 0
    # k_fwd/k_bwd diagonal-to-diagonal entries
    kf_r, kf_c, kf_i = [], [], []
    kb_r, kb_c, kb_i = [], [], []
    # Coherent -1j * omega_t[m] and +1j * omega_t[m] entries
    neg_r, neg_c, neg_m = [], [], []
    pos_r, pos_c, pos_m = [], [], []

    def reg(r, c):
        nonlocal u_bw, l_bw
        if c > r:
            u_bw = max(u_bw, c - r)
        elif r > c:
            l_bw = max(l_bw, r - c)

    for idx, (i, j) in enumerate(pairs):
        if i == j:
            if i > 0:
                c = idx_map[(i - 1, i - 1)]
                kf_r.append(idx); kf_c.append(c); kf_i.append(i - 1); reg(idx, c)
                if (i - 1, i) in idx_map:
                    c1 = idx_map[(i - 1, i)]; c2 = idx_map[(i, i - 1)]
                    neg_r.append(idx); neg_c.append(c1); neg_m.append(i - 1); reg(idx, c1)
                    pos_r.append(idx); pos_c.append(c2); pos_m.append(i - 1); reg(idx, c2)
            if i < L - 1:
                c = idx_map[(i + 1, i + 1)]
                kb_r.append(idx); kb_c.append(c); kb_i.append(i); reg(idx, c)
                if (i + 1, i) in idx_map:
                    c1 = idx_map[(i + 1, i)]; c2 = idx_map[(i, i + 1)]
                    neg_r.append(idx); neg_c.append(c1); neg_m.append(i); reg(idx, c1)
                    pos_r.append(idx); pos_c.append(c2); pos_m.append(i); reg(idx, c2)
        else:
            if i > 0 and (i - 1, j) in idx_map:
                c = idx_map[(i - 1, j)]
                neg_r.append(idx); neg_c.append(c); neg_m.append(i - 1); reg(idx, c)
            if i < L - 1 and (i + 1, j) in idx_map:
                c = idx_map[(i + 1, j)]
                neg_r.append(idx); neg_c.append(c); neg_m.append(i); reg(idx, c)
            if j > 0 and (i, j - 1) in idx_map:
                c = idx_map[(i, j - 1)]
                pos_r.append(idx); pos_c.append(c); pos_m.append(j - 1); reg(idx, c)
            if j < L - 1 and (i, j + 1) in idx_map:
                c = idx_map[(i, j + 1)]
                pos_r.append(idx); pos_c.append(c); pos_m.append(j); reg(idx, c)

    def to_band(r_list, c_list):
        r_arr = np.array(r_list, dtype=np.int32)
        c_arr = np.array(c_list, dtype=np.int32)
        return (u_bw + r_arr - c_arr), c_arr

    return {
        "N_var": N_var,
        "l_bw": l_bw,
        "u_bw": u_bw,
        "diag_idx": diag_idx,
        "off_idx": off_idx,
        "off_i": off_i,
        "off_j": off_j,
        "kf_br": to_band(kf_r, kf_c)[0],
        "kf_bc": to_band(kf_r, kf_c)[1],
        "kf_i": np.array(kf_i, dtype=np.int32),
        "kb_br": to_band(kb_r, kb_c)[0],
        "kb_bc": to_band(kb_r, kb_c)[1],
        "kb_i": np.array(kb_i, dtype=np.int32),
        "neg_br": to_band(neg_r, neg_c)[0],
        "neg_bc": to_band(neg_r, neg_c)[1],
        "neg_m": np.array(neg_m, dtype=np.int32),
        "pos_br": to_band(pos_r, pos_c)[0],
        "pos_bc": to_band(pos_r, pos_c)[1],
        "pos_m": np.array(pos_m, dtype=np.int32),
    }


def score_models_on_windows(seqs: list[str]) -> dict[str, np.ndarray]:
    """
    Evaluate all 12 zero-refit physical/null/composition models at window center index 20.
    Reuses a single parameter build and H_CT eigendecomposition per unique sequence across
    all 12 models, with exact pre-indexed banded linear solves for ClassHop and Legacy HS.
    """
    from scipy.linalg import solve_banded

    n = len(seqs)
    out = {m: np.empty(n, dtype=float) for m in MODEL_ORDER}
    L = 41
    gamma_bath = 1.0e11
    gamma_phi = 1.0e13
    k_hop_ref = 5.0e10
    inv_t_ref_sq = 1.0 / (0.085 ** 2)
    kbt = m5.KBT_EV
    inv_kbt = 1.0 / kbt
    inv_hbar = 1.0 / m5.HBAR_EV_S
    idx_off = np.arange(L - 1)
    p0_uni = np.full(L, 1.0 / L, dtype=float)
    neg_p0 = -p0_uni

    # Precomputed banded layout for Legacy Haken-Strobl (L=41, B=3)
    hs = _precompute_hs_band_layout(L=L, B=3)
    N_var = hs["N_var"]
    l_bw, u_bw = hs["l_bw"], hs["u_bw"]
    hs_ab = np.zeros((l_bw + u_bw + 1, N_var), dtype=np.complex128)
    hs_rhs = np.zeros(N_var, dtype=np.complex128)
    hs_rhs[hs["diag_idx"]] = -1.0 / L
    hs_center_idx = int(hs["diag_idx"][CENTER_IDX])
    se_pref_table = (0.0, 1.0e10 * math.exp(-0.7 * 3.4 * 1), 1.0e10 * math.exp(-0.7 * 3.4 * 2), 1.0e10 * math.exp(-0.7 * 3.4 * 3))

    ab_nn = np.zeros((3, L), dtype=float)
    ab_se = np.zeros((9, L), dtype=float)

    for i, seq in enumerate(seqs):
        eps, t_nn, k_trap, purine, _ = m5.build_duplex_tb_params(seq, g4_bonus=True, uniform_g_ktrap=False)

        # Single eigendecomposition of H_CT shared across Davies_GKSL, Metropolis, NoBath, UnifK, FullH_Gibbs
        H_CT = np.diag(eps)
        H_CT[idx_off, idx_off + 1] = t_nn
        H_CT[idx_off + 1, idx_off] = t_nn
        evals, U = np.linalg.eigh(H_CT)
        U2 = U * U
        O = U2.T @ U2
        np.fill_diagonal(O, 0.0)
        dE = evals[:, None] - evals[None, :]
        kappa = U2.T @ k_trap
        p0_eig = U2.T @ p0_uni
        u2_c = U2[CENTER_IDX, :]
        kc = float(k_trap[CENTER_IDX])

        # 1. Primary Davies_GKSL (Glauber Eq. S4)
        W_gl = gamma_bath * O / (1.0 + np.exp(np.clip(dE * inv_kbt, -700.0, 700.0)))
        np.fill_diagonal(W_gl, 0.0)
        col_gl = np.sum(W_gl, axis=0)
        M_gl = W_gl.copy()
        M_gl[np.arange(L), np.arange(L)] = -(col_gl + kappa)
        R_gl = np.linalg.solve(M_gl, -p0_eig)
        out["Davies_GKSL"][i] = L * kc * float(u2_c @ R_gl)

        # 2. Davies_Metropolis (v2.0 ablation)
        W_mt = gamma_bath * O * np.exp(-np.maximum(0.0, dE) * inv_kbt)
        np.fill_diagonal(W_mt, 0.0)
        M_mt = W_mt.copy()
        M_mt[np.arange(L), np.arange(L)] = -(np.sum(W_mt, axis=0) + kappa)
        R_mt = np.linalg.solve(M_mt, -p0_eig)
        out["Davies_Metropolis"][i] = L * kc * float(u2_c @ R_mt)

        # 3. Davies_NoBath (W = 0; retains eigenstate projection + trapping)
        R_nb = p0_eig / kappa
        out["Davies_NoBath"][i] = L * kc * float(u2_c @ R_nb)

        # 4. Davies_UnifK (Glauber Eq. S4 with uniform G*C trapping = 1e7, A*T = 1e3)
        k_unif = np.where(np.fromiter((p == "G" for p in purine), dtype=bool, count=L), 1.0e7, 1.0e3)
        kappa_u = U2.T @ k_unif
        M_gu = W_gl.copy()
        M_gu[np.arange(L), np.arange(L)] = -(col_gl + kappa_u)
        R_gu = np.linalg.solve(M_gu, -p0_eig)
        out["Davies_UnifK"][i] = L * float(k_unif[CENTER_IDX]) * float(u2_c @ R_gu)

        # 5. FullH_Gibbs (coupled-H Gibbs populations projected to sites * k_trap)
        p_eig_g = np.exp(-(evals - float(np.min(evals))) * inv_kbt)
        p_eig_g /= float(np.sum(p_eig_g))
        p_site_g = U2 @ p_eig_g
        w_fg = k_trap * p_site_g
        out["FullH_Gibbs"][i] = L * float(w_fg[CENTER_IDX] / np.sum(w_fg))

        # Shared nearest-neighbor detailed-balance hopping rates (used by ClassHop_NN, SE, Legacy HS)
        pref = np.where(t_nn > 0.0, k_hop_ref * (t_nn * t_nn) * inv_t_ref_sq, 0.0)
        dE_nn = eps[1:] - eps[:-1]
        k_fwd = pref * np.exp(-np.maximum(0.0, dE_nn) * inv_kbt)
        k_bwd = pref * np.exp(-np.maximum(0.0, -dE_nn) * inv_kbt)
        k_out = np.zeros(L, dtype=float)
        k_out[:-1] += k_fwd
        k_out[1:] += k_bwd

        # 6. ClassHop_NN (tridiagonal banded solve)
        ab_nn[0, 1:] = k_bwd
        ab_nn[1, :] = -(k_out + k_trap)
        ab_nn[2, :-1] = k_fwd
        R_nn = solve_banded((1, 1), ab_nn, neg_p0, overwrite_ab=False, overwrite_b=False, check_finite=False)
        out["ClassHop_NN"][i] = L * kc * float(R_nn[CENTER_IDX])

        # 7. ClassHop_SE (banded solve, max bridge = 3 -> bandwidth <= 4)
        ab_se.fill(0.0)
        ab_se[3, 1:] = k_bwd
        ab_se[4, :] = -(k_out + k_trap)
        ab_se[5, :-1] = k_fwd
        g_idx = [idx_g for idx_g, p_ch in enumerate(purine) if p_ch == "G"]
        for k_g in range(len(g_idx) - 1):
            gi, gj = g_idx[k_g], g_idx[k_g + 1]
            nb = gj - gi - 1
            if 1 <= nb <= 3:
                pse = se_pref_table[nb]
                dE_se = eps[gj] - eps[gi]
                w_ji = pse * math.exp(-max(0.0, dE_se) * inv_kbt)
                w_ij = pse * math.exp(-max(0.0, -dE_se) * inv_kbt)
                ab_se[4 + gj - gi, gi] += w_ji
                ab_se[4 + gi - gj, gj] += w_ij
                ab_se[4, gi] -= w_ji
                ab_se[4, gj] -= w_ij
        R_se = solve_banded((4, 4), ab_se, neg_p0, overwrite_ab=False, overwrite_b=False, check_finite=False)
        out["ClassHop_SE"][i] = L * kc * float(R_se[CENTER_IDX])

        # 8. Boltzmann_Eq (uncoupled global Boltzmann equilibrium)
        e_sh = eps - float(np.min(eps))
        w_bz = k_trap * np.exp(-e_sh * inv_kbt)
        out["Boltzmann_Eq"][i] = L * float(w_bz[CENTER_IDX] / np.sum(w_bz))

        # 9. RateNorm (local normalized trapping rate)
        out["RateNorm"][i] = L * float(kc / np.sum(k_trap))

        # 10. Flank_NoGG (11-bp flanking A:T fraction excluding matched central 3-mer)
        flank = seq[15:19] + seq[22:26]
        out["Flank_NoGG"][i] = float((flank.count("A") + flank.count("T")) / 8.0)

        # 11. Legacy_HakenStrobl_v1 (exact pre-indexed banded solve, band_width=3)
        omega_eps = eps * inv_hbar
        omega_t = t_nn * inv_hbar
        hs_ab.fill(0.0)
        hs_ab[u_bw, hs["diag_idx"]] = -(k_trap + k_out)
        oi, oj = hs["off_i"], hs["off_j"]
        hs_ab[u_bw, hs["off_idx"]] = (
            -1j * (omega_eps[oi] - omega_eps[oj])
            - (gamma_phi + 0.5 * (k_trap[oi] + k_trap[oj] + k_out[oi] + k_out[oj]))
        )
        hs_ab[hs["kf_br"], hs["kf_bc"]] = k_fwd[hs["kf_i"]]
        hs_ab[hs["kb_br"], hs["kb_bc"]] = k_bwd[hs["kb_i"]]
        hs_ab[hs["neg_br"], hs["neg_bc"]] = -1j * omega_t[hs["neg_m"]]
        hs_ab[hs["pos_br"], hs["pos_bc"]] = 1j * omega_t[hs["pos_m"]]
        hs_sol = solve_banded((l_bw, u_bw), hs_ab, hs_rhs, overwrite_ab=False, overwrite_b=False, check_finite=False)
        out["Legacy_HakenStrobl_v1"][i] = L * kc * float(hs_sol[hs_center_idx].real)

        # 12. Exploratory GT_Strand_Count (oriented G+T fraction across 41-bp window)
        out["GT_Strand_Count"][i] = float((seq.count("G") + seq.count("T")) / L)

    return out


def estimate_source_to_trap_distance_bp(seqs: list[str]) -> dict[str, float]:
    """
    Compute exact physical hole migration distance E[|i_trap - i_inj|] from the
    Glauber Davies-GKSL Green's function G_{ij} = P(trap at i | injected at j)
    for holes trapping at center site 20 under uniform injection.
    """
    L = 41
    gamma_bath = 1.0e11
    kbt = m5.KBT_EV
    idx_off = np.arange(L - 1)
    dists_vec = np.abs(np.arange(L, dtype=float) - CENTER_IDX)
    mean_d_list = []
    med_d_list = []
    p90_d_list = []
    frac_ge5_list = []
    for seq in seqs:
        eps, t_nn, k_trap, _, _ = m5.build_duplex_tb_params(seq, g4_bonus=True, uniform_g_ktrap=False)
        H_CT = np.diag(eps)
        H_CT[idx_off, idx_off + 1] = t_nn
        H_CT[idx_off + 1, idx_off] = t_nn
        evals, U = np.linalg.eigh(H_CT)
        U2 = U * U
        O = U2.T @ U2
        np.fill_diagonal(O, 0.0)
        dE = evals[:, None] - evals[None, :]
        W_gl = gamma_bath * O / (1.0 + np.exp(np.clip(dE / kbt, -700.0, 700.0)))
        np.fill_diagonal(W_gl, 0.0)
        kappa = U2.T @ k_trap
        M_gl = W_gl - np.diag(np.sum(W_gl, axis=0) + kappa)
        # Row CENTER_IDX of G_{i, j} = k_trap[i] * (U2 @ (-M_gl^{-1}) @ U2^T)[i, j]
        # Solve (-M_gl.T) y = U2[CENTER_IDX, :]^T -> contrib[j] = k_trap[c] * (U2 @ y)[j]
        y = np.linalg.solve(-M_gl.T, U2[CENTER_IDX, :])
        w_src = np.maximum(0.0, U2 @ y)
        s = float(np.sum(w_src))
        if s <= 0.0:
            continue
        p_src = w_src / s
        mean_d_list.append(float(np.sum(p_src * dists_vec)))
        frac_ge5_list.append(float(np.sum(p_src[dists_vec >= 5.0])))
        # Order by distance for median & 90th percentile
        order = np.argsort(dists_vec)
        cdf = np.cumsum(p_src[order])
        med_d_list.append(float(dists_vec[order[np.searchsorted(cdf, 0.50)]]))
        p90_d_list.append(float(dists_vec[order[np.searchsorted(cdf, 0.90)]]))
    return {
        "n_windows": len(mean_d_list),
        "mean_migration_bp": float(np.mean(mean_d_list)),
        "median_of_window_means_bp": float(np.median(mean_d_list)),
        "mean_median_dist_bp": float(np.mean(med_d_list)),
        "mean_p90_dist_bp": float(np.mean(p90_d_list)),
        "mean_frac_ge5bp": float(np.mean(frac_ge5_list)),
    }


def compute_matched_concordance_per_case(
    case_scores: np.ndarray, ctrl_scores: np.ndarray, offsets: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Tie-tolerant matched concordance per case:
      two scores x, y are tied iff |x - y| <= TIE_ATOL + TIE_RTOL * max(|x|, |y|).
    """
    n_cases = len(case_scores)
    conc = np.empty(n_cases, dtype=float)
    diff = np.empty(n_cases, dtype=float)
    for i in range(n_cases):
        lo = int(offsets[i])
        hi = int(offsets[i + 1])
        cs = ctrl_scores[lo:hi]
        x = float(case_scores[i])
        tol = TIE_ATOL + TIE_RTOL * np.maximum(abs(x), np.abs(cs))
        d = x - cs
        wins = (d > tol).astype(float)
        ties = (np.abs(d) <= tol).astype(float)
        conc[i] = float(np.mean(wins + 0.5 * ties))
        diff[i] = float(x - np.mean(cs))
    return conc, diff


def make_block_boot_weights(bin_ids: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT):
    """
    Precompute 5 kb genomic-block bootstrap resample counts (n_boot, n_bins)
    and bin membership mapping for fast vectorized case-weighted and equal-region-weighted
    percentile intervals.
    """
    uniq_bins, inv = np.unique(bin_ids, return_inverse=True)
    n_bins = len(uniq_bins)
    counts_per_bin = np.bincount(inv, minlength=n_bins).astype(float)
    # Resample n_bins nonempty bins with replacement
    sampled_bins = rng.integers(0, n_bins, size=(n_boot, n_bins))
    # Exact flat bincount -> float64 matrix for BLAS-accelerated dgemv (integers exact in float64)
    flat_idx = sampled_bins + (np.arange(n_boot, dtype=np.int64)[:, None] * n_bins)
    boot_bin_mult = (
        np.bincount(flat_idx.ravel(), minlength=n_boot * n_bins)
        .reshape(n_boot, n_bins)
        .astype(np.float64)
    )
    return uniq_bins, inv, counts_per_bin, boot_bin_mult


def block_bootstrap_stats(
    arr: np.ndarray,
    inv: np.ndarray,
    counts_per_bin: np.ndarray,
    boot_bin_mult: np.ndarray,
) -> dict[str, float]:
    """
    Compute BOTH case-weighted (retaining equal weight per case within resampled 5 kb bins)
    AND equal-5kb-region-weighted point estimates, 95% CIs, and simulated two-sided tail
    fractions against 0.
    """
    n_bins = len(counts_per_bin)
    bin_sums = np.bincount(inv, weights=arr, minlength=n_bins)
    bin_means = bin_sums / counts_per_bin

    # Case-weighted point & bootstrap
    est_case = float(np.sum(bin_sums) / np.sum(counts_per_bin))
    boot_case_num = boot_bin_mult @ bin_sums
    boot_case_den = boot_bin_mult @ counts_per_bin
    boot_case = boot_case_num / boot_case_den
    lo_case = float(np.percentile(boot_case, 2.5))
    hi_case = float(np.percentile(boot_case, 97.5))
    p_le_c = float(np.mean(boot_case <= 0.0))
    p_ge_c = float(np.mean(boot_case >= 0.0))
    tail_case = float(min(1.0, 2.0 * min(p_le_c, p_ge_c)))

    # Equal-5kb-region-weighted point & bootstrap
    est_reg = float(np.mean(bin_means))
    boot_reg = (boot_bin_mult @ bin_means) / float(n_bins)
    lo_reg = float(np.percentile(boot_reg, 2.5))
    hi_reg = float(np.percentile(boot_reg, 97.5))
    p_le_r = float(np.mean(boot_reg <= 0.0))
    p_ge_r = float(np.mean(boot_reg >= 0.0))
    tail_reg = float(min(1.0, 2.0 * min(p_le_r, p_ge_r)))

    return {
        "est_case": est_case,
        "lo_case": lo_case,
        "hi_case": hi_case,
        "tail_case": tail_case,
        "est_reg": est_reg,
        "lo_reg": lo_reg,
        "hi_reg": hi_reg,
        "tail_reg": tail_reg,
        "n_bins": int(n_bins),
    }


def pooled_auroc(cases: np.ndarray, ctrls: np.ndarray) -> tuple[float, float]:
    res = mannwhitneyu(cases, ctrls, alternative="two-sided")
    auc = float(res.statistic / (len(cases) * len(ctrls)))
    return auc, float(res.pvalue)


def encode_positional_features(seqs: list[str]) -> np.ndarray:
    """One-hot base identity at each of 41 positions (41 * 4 = 164 features)."""
    base_map = {"A": 0, "C": 1, "G": 2, "T": 3}
    X = np.zeros((len(seqs), 41 * 4), dtype=np.float32)
    for i, s in enumerate(seqs):
        for pos, ch in enumerate(s):
            X[i, pos * 4 + base_map[ch]] = 1.0
    return X


def encode_base_dinuc_features(seqs: list[str]) -> np.ndarray:
    """4 mononucleotide + 16 dinucleotide counts across the 41-bp oriented window (20 features)."""
    bases = "ACGT"
    bmap = {b: k for k, b in enumerate(bases)}
    dmap = {a + b: 4 + 4 * i + j for i, a in enumerate(bases) for j, b in enumerate(bases)}
    X = np.zeros((len(seqs), 20), dtype=np.float32)
    for i, s in enumerate(seqs):
        for ch in s:
            X[i, bmap[ch]] += 1.0
        for p in range(len(s) - 1):
            X[i, dmap[s[p : p + 2]]] += 1.0
    return X


def fit_pairwise_logistic(
    X_case: np.ndarray, X_ctrl: np.ndarray, offsets: np.ndarray, train_mask: np.ndarray
) -> LogisticRegression:
    """
    Fit L2-regularized pairwise logistic ranking model on case-control feature differences
    with unit total weight per matched case set (symmetrized +/- differences, zero intercept).
    """
    diffs = []
    weights = []
    for i in np.where(train_mask)[0]:
        lo, hi = int(offsets[i]), int(offsets[i + 1])
        m = hi - lo
        if m <= 0:
            continue
        d = X_case[i : i + 1] - X_ctrl[lo:hi]
        diffs.append(d)
        weights.append(np.full(m, 1.0 / m, dtype=np.float64))
    D = np.vstack(diffs)
    W = np.concatenate(weights)
    X_fit = np.vstack([D, -D])
    y_fit = np.concatenate([np.ones(len(D), dtype=np.int32), np.zeros(len(D), dtype=np.int32)])
    w_fit = np.concatenate([W, W])
    clf = LogisticRegression(C=1.0, fit_intercept=False, max_iter=500, solver="lbfgs")
    clf.fit(X_fit, y_fit, sample_weight=w_fit)
    return clf


def score_pairwise_logistic(
    clf: LogisticRegression,
    X_case: np.ndarray,
    X_ctrl: np.ndarray,
    offsets: np.ndarray,
    test_idx: np.ndarray,
) -> np.ndarray:
    w = clf.coef_.ravel()
    s_case = X_case @ w
    s_ctrl = X_ctrl @ w
    out = np.empty(len(test_idx), dtype=float)
    for k, i in enumerate(test_idx):
        lo, hi = int(offsets[i]), int(offsets[i + 1])
        cs = s_ctrl[lo:hi]
        x = float(s_case[i])
        tol = TIE_ATOL + TIE_RTOL * np.maximum(abs(x), np.abs(cs))
        d = x - cs
        out[k] = float(np.mean((d > tol).astype(float) + 0.5 * (np.abs(d) <= tol).astype(float)))
    return out


def run_overlap_free_1mb_cv(
    cases_seq: list[str],
    ctrls_seq: list[str],
    case_pos: np.ndarray,
    ctrl_pos: np.ndarray,
    offsets: np.ndarray,
    X_case: np.ndarray,
    X_ctrl: np.ndarray,
    subset_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    1 Mb genomic-block 5-fold CV excluding training sets that share ANY exact window
    string OR lie within +/-40 bp of ANY test case OR test control coordinate.
    Returns (oof_conc_for_subset, bin_ids_for_subset).
    """
    n_cases = len(cases_seq)
    if subset_mask is None:
        subset_mask = np.ones(n_cases, dtype=bool)
    sub_idx = np.where(subset_mask)[0]
    blocks = np.unique(case_pos[sub_idx] // BLOCK_1MB)
    # Deterministic fold assignment by sorted 1 Mb block index mod 5
    block_to_fold = {int(b): int(k % 5) for k, b in enumerate(blocks)}
    case_fold = np.array([block_to_fold.get(int(p // BLOCK_1MB), -1) for p in case_pos], dtype=int)

    # Precompute all coordinates & strings per matched set (case + its controls)
    set_coords = []
    set_strings = []
    for i in range(n_cases):
        lo, hi = int(offsets[i]), int(offsets[i + 1])
        c_arr = np.empty(1 + (hi - lo), dtype=np.int64)
        c_arr[0] = case_pos[i]
        c_arr[1:] = ctrl_pos[lo:hi]
        set_coords.append(c_arr)
        s_set = {cases_seq[i]}
        for j in range(lo, hi):
            s_set.add(ctrls_seq[j])
        set_strings.append(s_set)

    oof_conc = np.full(n_cases, np.nan, dtype=float)
    for f in range(5):
        test_mask = subset_mask & (case_fold == f)
        test_idx = np.where(test_mask)[0]
        if len(test_idx) == 0:
            continue
        test_strings = set()
        test_coords_list = []
        for i in test_idx:
            test_strings |= set_strings[i]
            test_coords_list.append(set_coords[i])
        test_coords = np.sort(np.unique(np.concatenate(test_coords_list)))

        # Exclude any training set sharing exact string OR within +/-40 bp of any test coordinate
        train_mask = subset_mask & (case_fold != f)
        for i in np.where(train_mask)[0]:
            if not set_strings[i].isdisjoint(test_strings):
                train_mask[i] = False
                continue
            # Vectorized +/-40 bp check via searchsorted
            coords_i = set_coords[i]
            pos_ins = np.searchsorted(test_coords, coords_i)
            near = False
            for c_val, p_ins in zip(coords_i, pos_ins):
                if p_ins < len(test_coords) and abs(int(test_coords[p_ins]) - int(c_val)) <= 40:
                    near = True
                    break
                if p_ins > 0 and abs(int(test_coords[p_ins - 1]) - int(c_val)) <= 40:
                    near = True
                    break
            if near:
                train_mask[i] = False

        if np.sum(train_mask) < 20:
            continue
        clf = fit_pairwise_logistic(X_case, X_ctrl, offsets, train_mask)
        oof_conc[test_idx] = score_pairwise_logistic(clf, X_case, X_ctrl, offsets, test_idx)

    valid = subset_mask & np.isfinite(oof_conc)
    return oof_conc[valid], (case_pos[valid] // BIN_SIZE)


def load_chromosome_bundle(npz, chr_key: str | None) -> dict:
    """
    Unpack one chromosome's cohorts & metadata from either the chr22 single-chrom NPZ
    (chr_key=None) or the unseen chr21/chr20 multi-chrom NPZ (chr_key='chr21' or 'chr20').
    """
    meta_root = json.loads(str(npz["metadata_json"].item()))
    if chr_key is None:
        meta = meta_root
        pfx = ""
    else:
        meta = meta_root["per_chromosome"][chr_key]
        pfx = f"{chr_key}_"

    cohorts_data = {}
    for cid, clbl, ccode in COHORTS:
        k = f"{pfx}{ccode}"
        cases_seq = [b.decode("ascii") for b in npz[f"{k}_cases"]]
        ctrls_seq = [b.decode("ascii") for b in npz[f"{k}_ctrls"]]
        case_pos = npz[f"{k}_pos"].astype(np.int64)
        ctrl_pos = npz[f"{k}_ctrl_pos"].astype(np.int64)
        offsets = npz[f"{k}_off"].astype(np.int64)
        is_gt = npz[f"{k}_is_gt_repeat"].astype(bool)
        is_lc = npz[f"{k}_is_low_complexity"].astype(bool)
        # Compute bin counts to identify singleton 5 kb bins
        bins = case_pos // BIN_SIZE
        u_b, inv_b, cnt_b = np.unique(bins, return_inverse=True, return_counts=True)
        is_singleton = cnt_b[inv_b] == 1
        cohorts_data[cid] = {
            "label": clbl,
            "code": ccode,
            "cases_seq": cases_seq,
            "ctrls_seq": ctrls_seq,
            "case_pos": case_pos,
            "ctrl_pos": ctrl_pos,
            "offsets": offsets,
            "bin_ids": bins,
            "is_gt_repeat": is_gt,
            "is_low_complexity": is_lc,
            "is_non_rep": ~is_lc,
            "is_singleton_5kb": is_singleton,
            "is_singleton_nonrep": is_singleton & (~is_lc),
        }
    return {"meta": meta, "cohorts": cohorts_data}


def merge_bundles(b1: dict, b2: dict, chr1_id: int = 21, chr2_id: int = 20) -> dict:
    """Pool two unseen chromosome bundles with disjoint global 5 kb bin IDs."""
    merged_cohorts = {}
    offset_bin = 1_000_000_000  # separates chromosome bin IDs cleanly
    for cid, clbl, ccode in COHORTS:
        d1 = b1["cohorts"][cid]
        d2 = b2["cohorts"][cid]
        off1 = d1["offsets"]
        off2 = d2["offsets"] + len(d1["ctrls_seq"])
        offsets = np.concatenate([off1[:-1], off2])
        merged_cohorts[cid] = {
            "label": clbl,
            "code": ccode,
            "cases_seq": d1["cases_seq"] + d2["cases_seq"],
            "ctrls_seq": d1["ctrls_seq"] + d2["ctrls_seq"],
            "case_pos": np.concatenate([d1["case_pos"], d2["case_pos"]]),
            "ctrl_pos": np.concatenate([d1["ctrl_pos"], d2["ctrl_pos"]]),
            "offsets": offsets,
            "bin_ids": np.concatenate([d1["bin_ids"] + chr1_id * offset_bin, d2["bin_ids"] + chr2_id * offset_bin]),
            "is_gt_repeat": np.concatenate([d1["is_gt_repeat"], d2["is_gt_repeat"]]),
            "is_low_complexity": np.concatenate([d1["is_low_complexity"], d2["is_low_complexity"]]),
            "is_non_rep": np.concatenate([d1["is_non_rep"], d2["is_non_rep"]]),
            "is_singleton_5kb": np.concatenate([d1["is_singleton_5kb"], d2["is_singleton_5kb"]]),
            "is_singleton_nonrep": np.concatenate([d1["is_singleton_nonrep"], d2["is_singleton_nonrep"]]),
        }
    return {"meta": None, "cohorts": merged_cohorts}


def main() -> None:
    t0 = time.time()
    print("=" * 84)
    print("MODULE 6 (v3.0.0): MULTI-CHROMOSOME HUMAN 8-oxoG-seq BENCHMARK (GSE272366)")
    print("Discovery: chr22 | Frozen External Validation: unseen chr21 & chr20 | Glauber Eq. S4")
    print("=" * 84)

    for p in (INPUT_CHR22, INPUT_UNSEEN):
        if not p.exists():
            raise FileNotFoundError(f"Missing verified input archive: {p}")

    npz22 = np.load(INPUT_CHR22, allow_pickle=True)
    npz_un = np.load(INPUT_UNSEEN, allow_pickle=True)

    b_chr22 = load_chromosome_bundle(npz22, None)
    b_chr21 = load_chromosome_bundle(npz_un, "chr21")
    b_chr20 = load_chromosome_bundle(npz_un, "chr20")
    b_unseen_pool = merge_bundles(b_chr21, b_chr20, chr1_id=21, chr2_id=20)

    # -------------------------------------------------------------------------
    # STEP 1: Chromosome-Level Context, 5'-GG/3'-GG Polarity & G4 Motif Depletion
    # -------------------------------------------------------------------------
    context_rows = []
    chr_bundles_raw = [("chr22", b_chr22["meta"]), ("chr21", b_chr21["meta"]), ("chr20", b_chr20["meta"])]

    # Build pooled summary across all 3 chromosomes too
    pooled_cs = {}
    for key in ("same_5kb_bin_unhit_bg", "dual_plus_2of3", "triple_3of3"):
        d_pool = {
            "n_valid": sum(int(m["context_summary"][key]["n_valid"]) for _, m in chr_bundles_raw),
            "n_g4": sum(int(m["context_summary"][key]["n_g4"]) for _, m in chr_bundles_raw),
            "isoG": sum(int(m["context_summary"][key]["isoG"]) for _, m in chr_bundles_raw),
            "5pGG": sum(int(m["context_summary"][key]["5pGG"]) for _, m in chr_bundles_raw),
            "3pGG": sum(int(m["context_summary"][key]["3pGG"]) for _, m in chr_bundles_raw),
            "midGGG": sum(int(m["context_summary"][key]["midGGG"]) for _, m in chr_bundles_raw),
            "n_gt_repeat": sum(int(m["context_summary"][key]["n_gt_repeat"]) for _, m in chr_bundles_raw),
            "n_low_complexity": sum(int(m["context_summary"][key]["n_low_complexity"]) for _, m in chr_bundles_raw),
        }
        d_pool["mean_gc"] = float(
            sum(m["context_summary"][key]["mean_gc"] * m["context_summary"][key]["n_valid"] for _, m in chr_bundles_raw)
            / max(1, d_pool["n_valid"])
        )
        pooled_cs[key] = d_pool

    all_ctx_sets = [(c, m["context_summary"]) for c, m in chr_bundles_raw] + [("chr22_21_20_pooled", pooled_cs)]
    ctx_stats_cache = {}
    for chr_lbl, cs in all_ctx_sets:
        bg = cs["same_5kb_bin_unhit_bg"]
        dual = cs["dual_plus_2of3"]
        trip = cs["triple_3of3"]
        or_53_d, p_53_d = fisher_exact([[dual["5pGG"], dual["3pGG"]], [bg["5pGG"], bg["3pGG"]]])
        or_53_t, p_53_t = fisher_exact([[trip["5pGG"], trip["3pGG"]], [bg["5pGG"], bg["3pGG"]]])
        or_g4_d, p_g4_d = fisher_exact([[dual["n_g4"], dual["n_valid"] - dual["n_g4"]], [bg["n_g4"], bg["n_valid"] - bg["n_g4"]]])
        or_g4_t, p_g4_t = fisher_exact([[trip["n_g4"], trip["n_valid"] - trip["n_g4"]], [bg["n_g4"], bg["n_valid"] - bg["n_g4"]]])

        ctx_stats_cache[chr_lbl] = {
            "dual_5p_3p_ratio": float(dual["5pGG"] / max(1, dual["3pGG"])),
            "trip_5p_3p_ratio": float(trip["5pGG"] / max(1, trip["3pGG"])),
            "bg_5p_3p_ratio": float(bg["5pGG"] / max(1, bg["3pGG"])),
            "dual_5p_3p_OR": float(or_53_d),
            "dual_5p_3p_p": float(p_53_d),
            "trip_5p_3p_OR": float(or_53_t),
            "trip_5p_3p_p": float(p_53_t),
            "dual_g4_pct": float(100.0 * dual["n_g4"] / dual["n_valid"]),
            "trip_g4_pct": float(100.0 * trip["n_g4"] / trip["n_valid"]),
            "bg_g4_pct": float(100.0 * bg["n_g4"] / bg["n_valid"]),
            "dual_g4_OR": float(or_g4_d),
            "dual_g4_p": float(p_g4_d),
            "trip_g4_OR": float(or_g4_t),
            "trip_g4_p": float(p_g4_t),
        }

        for sname, d, or53, p53, org4, pg4 in [
            (f"Dual_plus_2of3_{chr_lbl}", dual, or_53_d, p_53_d, or_g4_d, p_g4_d),
            (f"Triple_3of3_{chr_lbl}", trip, or_53_t, p_53_t, or_g4_t, p_g4_t),
            (f"Same5kb_Unhit_BG_{chr_lbl}", bg, 1.0, 1.0, 1.0, 1.0),
        ]:
            nv = int(d["n_valid"])
            context_rows.append({
                "chromosome": chr_lbl,
                "stratum": sname,
                "n_valid_refG_sites": nv,
                "n_symmetric_G4_sites": int(d["n_g4"]),
                "g4_fraction_pct": 100.0 * d["n_g4"] / nv,
                "g4_OR_vs_BG": float(org4),
                "g4_fisher_p_vs_BG": float(pg4),
                "n_gt_repeat_sites": int(d["n_gt_repeat"]),
                "gt_repeat_pct": 100.0 * d["n_gt_repeat"] / nv,
                "n_low_complexity_sites": int(d["n_low_complexity"]),
                "low_complexity_pct": 100.0 * d["n_low_complexity"] / nv,
                "mean_41bp_GC": float(d["mean_gc"]),
                "n_isoG": int(d["isoG"]),
                "pct_isoG": 100.0 * d["isoG"] / nv,
                "n_5pGG": int(d["5pGG"]),
                "pct_5pGG": 100.0 * d["5pGG"] / nv,
                "n_3pGG": int(d["3pGG"]),
                "pct_3pGG": 100.0 * d["3pGG"] / nv,
                "n_midGGG": int(d["midGGG"]),
                "pct_midGGG": 100.0 * d["midGGG"] / nv,
                "ratio_5pGG_to_3pGG": float(d["5pGG"] / max(1, d["3pGG"])),
                "OR_5pGG_vs_3pGG_rel_BG": float(or53),
                "fisher_p_5pGG_vs_3pGG": float(p53),
            })

    ctx_df = pd.DataFrame(context_rows)
    ctx_df.to_csv(DATA_DIR / "m6_human_8oxog_gse272366_context.csv", index=False)

    print("\n--- Step 1: Multi-Chromosome Context, Polarity & G4 Motif Depletion ---")
    for chr_lbl in ("chr22", "chr21", "chr20", "chr22_21_20_pooled"):
        st = ctx_stats_cache[chr_lbl]
        print(
            f"  {chr_lbl:18s} | 5'GG/3'GG OR: Dual+={st['dual_5p_3p_OR']:.3f} (p={st['dual_5p_3p_p']:.2e}), "
            f"3/3={st['trip_5p_3p_OR']:.3f} (p={st['trip_5p_3p_p']:.2e}) | "
            f"G4 OR: Dual+={st['dual_g4_OR']:.3f} ({st['dual_g4_pct']:.3f}% vs {st['bg_g4_pct']:.3f}%, p={st['dual_g4_p']:.2e})"
        )

    # -------------------------------------------------------------------------
    # STEP 2: Global Deduplicated Scoring of All 12 Models Across chr22/21/20
    # -------------------------------------------------------------------------
    t_sc = time.time()
    all_unique_set = set()
    for bnd in (b_chr22, b_chr21, b_chr20):
        for cid, _, _ in COHORTS:
            d = bnd["cohorts"][cid]
            all_unique_set.update(d["cases_seq"])
            all_unique_set.update(d["ctrls_seq"])
    all_unique_seqs = sorted(all_unique_set)
    seq_to_idx = {s: k for k, s in enumerate(all_unique_seqs)}
    print(f"\n--- Step 2: Scoring 12 Zero-Refit Models on {len(all_unique_seqs):,} Unique 41-bp Windows ---")
    u_scores = score_models_on_windows(all_unique_seqs)
    print(f"  Scored all {len(all_unique_seqs):,} unique windows across 12 models in {time.time() - t_sc:.1f}s")

    # Compute exact Green's-function source-to-trap migration distance on chr22 t3gc cases
    dist_stats_chr22_t3gc = estimate_source_to_trap_distance_bp(
        b_chr22["cohorts"]["3of3_exact_3mer_exactGC_same5kb"]["cases_seq"]
    )
    dist_stats_chr22_nonrep = estimate_source_to_trap_distance_bp(
        [
            s for s, nr in zip(
                b_chr22["cohorts"]["3of3_exact_3mer_exactGC_same5kb"]["cases_seq"],
                b_chr22["cohorts"]["3of3_exact_3mer_exactGC_same5kb"]["is_non_rep"],
            ) if nr
        ]
    )
    print(
        f"  Exact Green's-function source-to-trap migration (chr22 3/3 3-mer+GC): "
        f"all mean={dist_stats_chr22_t3gc['mean_migration_bp']:.2f} bp "
        f"(p90={dist_stats_chr22_t3gc['mean_p90_dist_bp']:.2f} bp, frac>=5bp={100*dist_stats_chr22_t3gc['mean_frac_ge5bp']:.1f}%) | "
        f"non-rep mean={dist_stats_chr22_nonrep['mean_migration_bp']:.2f} bp "
        f"(p90={dist_stats_chr22_nonrep['mean_p90_dist_bp']:.2f} bp)"
    )

    # -------------------------------------------------------------------------
    # STEP 3: 5 kb Genomic-Block Bootstrap Model Discrimination (All 4 Splits)
    # -------------------------------------------------------------------------
    rng = np.random.default_rng(SEED)
    disc_rows = []
    strat_rows = []
    splits = [
        ("chr22_discovery", "chr22 (Discovery)", b_chr22),
        ("chr21_unseen", "chr21 (Unseen External)", b_chr21),
        ("chr20_unseen", "chr20 (Unseen External)", b_chr20),
        ("chr21_chr20_unseen_pooled", "chr21+chr20 (Pooled Unseen External)", b_unseen_pool),
    ]

    strat_models = [
        "Davies_GKSL",
        "Davies_Metropolis",
        "Davies_NoBath",
        "Davies_UnifK",
        "FullH_Gibbs",
        "ClassHop_NN",
        "RateNorm",
        "Boltzmann_Eq",
        "GT_Strand_Count",
    ]
    strat_cohorts = [
        "3of3_exact_3mer_same5kb",
        "3of3_exact_3mer_exactGC_same5kb",
        "2plus3_exact_3mer_exactGC_same5kb",
        "3of3_exact_3mer_exactGC_exactGT_same5kb",
    ]

    plot_cache: dict = {
        "version": "3.0.0",
        "bath_law": "glauber_eq_S4",
        "accession": b_chr22["meta"]["accession"],
        "citation": b_chr22["meta"]["citation"],
        "reference": b_chr22["meta"]["reference"],
        "context_stats": ctx_stats_cache,
        "migration_distance_chr22_t3gc_all": dist_stats_chr22_t3gc,
        "migration_distance_chr22_t3gc_nonrep": dist_stats_chr22_nonrep,
        "splits": {},
        "stratified": {},
        "cv_and_transfer": {},
    }

    print("\n--- Step 3: Zero-Refit 5 kb Block-Bootstrap Discrimination Across chr22, chr21, chr20 ---")
    for split_id, split_lbl, bnd in splits:
        plot_cache["splits"][split_id] = {}
        plot_cache["stratified"][split_id] = {}
        print(f"\n  === Split: {split_lbl} ===")
        for cid, clbl, _ in COHORTS:
            d = bnd["cohorts"][cid]
            cases_seq = d["cases_seq"]
            ctrls_seq = d["ctrls_seq"]
            offsets = d["offsets"]
            bin_ids = d["bin_ids"]
            n_cases = len(cases_seq)
            n_ctrls = len(ctrls_seq)

            c_idx = np.array([seq_to_idx[s] for s in cases_seq], dtype=int)
            k_idx = np.array([seq_to_idx[s] for s in ctrls_seq], dtype=int)

            uniq_bins, inv, cnt_per_bin, boot_mult = make_block_boot_weights(bin_ids, rng, N_BOOT)

            conc_map: dict[str, np.ndarray] = {}
            diff_map: dict[str, np.ndarray] = {}
            for m in MODEL_ORDER:
                conc_m, diff_m = compute_matched_concordance_per_case(
                    u_scores[m][c_idx], u_scores[m][k_idx], offsets
                )
                conc_map[m] = conc_m
                diff_map[m] = diff_m

            dav_conc = conc_map["Davies_GKSL"]
            cohort_cache = {
                "label": clbl,
                "n_cases": n_cases,
                "n_controls": n_ctrls,
                "n_5kb_bins": len(uniq_bins),
                "n_gt_repeat_cases": int(np.sum(d["is_gt_repeat"])),
                "n_low_complexity_cases": int(np.sum(d["is_low_complexity"])),
                "n_non_rep_cases": int(np.sum(d["is_non_rep"])),
                "models": {},
            }

            for m in MODEL_ORDER:
                cs_arr = u_scores[m][c_idx]
                ks_arr = u_scores[m][k_idx]
                auc_pool, p_pool = pooled_auroc(cs_arr, ks_arr)
                conc_m = conc_map[m]
                diff_m = diff_map[m]

                bs = block_bootstrap_stats(conc_m - 0.5, inv, cnt_per_bin, boot_mult)
                c_est = bs["est_case"] + 0.5
                c_lo = bs["lo_case"] + 0.5
                c_hi = bs["hi_case"] + 0.5
                c_reg = bs["est_reg"] + 0.5
                c_reg_lo = bs["lo_reg"] + 0.5
                c_reg_hi = bs["hi_reg"] + 0.5

                nz_c = conc_m - 0.5
                p_wilc_05 = float(wilcoxon(nz_c, alternative="two-sided").pvalue) if np.any(nz_c != 0.0) else 1.0

                delta_dav = dav_conc - conc_m
                if m == "Davies_GKSL":
                    d_est = d_lo = d_hi = d_reg = d_reg_lo = d_reg_hi = 0.0
                    d_tail = d_reg_tail = p_wilc_d = 1.0
                else:
                    dbs = block_bootstrap_stats(delta_dav, inv, cnt_per_bin, boot_mult)
                    d_est, d_lo, d_hi, d_tail = dbs["est_case"], dbs["lo_case"], dbs["hi_case"], dbs["tail_case"]
                    d_reg, d_reg_lo, d_reg_hi, d_reg_tail = dbs["est_reg"], dbs["lo_reg"], dbs["hi_reg"], dbs["tail_reg"]
                    p_wilc_d = float(wilcoxon(delta_dav, alternative="two-sided").pvalue) if np.any(delta_dav != 0.0) else 1.0

                row = {
                    "split_id": split_id,
                    "split_label": split_lbl,
                    "cohort_id": cid,
                    "cohort_label": clbl,
                    "n_cases": n_cases,
                    "n_controls": n_ctrls,
                    "n_5kb_bins": len(uniq_bins),
                    "model": m,
                    "matched_concordance": c_est,
                    "concordance_block5kb_ci95_lo": c_lo,
                    "concordance_block5kb_ci95_hi": c_hi,
                    "block5kb_boot_tail_vs_0p5": bs["tail_case"],
                    "wilcoxon_p_vs_0p5": p_wilc_05,
                    "region_weighted_concordance": c_reg,
                    "region_weighted_ci95_lo": c_reg_lo,
                    "region_weighted_ci95_hi": c_reg_hi,
                    "pooled_auroc": auc_pool,
                    "pooled_mwu_p": p_pool,
                    "mean_case_score": float(np.mean(cs_arr)),
                    "mean_ctrl_score": float(np.mean(ks_arr)),
                    "case_over_ctrl_ratio": float(np.mean(cs_arr) / max(1e-18, np.mean(ks_arr))),
                    "mean_paired_score_diff": float(np.mean(diff_m)),
                    "delta_Davies_minus_model": d_est,
                    "delta_block5kb_ci95_lo": d_lo,
                    "delta_block5kb_ci95_hi": d_hi,
                    "delta_block5kb_boot_tail": d_tail,
                    "delta_wilcoxon_p": p_wilc_d,
                    "region_weighted_delta_Davies_minus_model": d_reg,
                    "region_weighted_delta_ci95_lo": d_reg_lo,
                    "region_weighted_delta_ci95_hi": d_reg_hi,
                }
                disc_rows.append(row)
                cohort_cache["models"][m] = row

            plot_cache["splits"][split_id][cid] = cohort_cache

            if cid in ("3of3_exact_3mer_exactGC_same5kb", "2plus3_exact_3mer_exactGC_same5kb", "3of3_exact_3mer_exactGC_exactGT_same5kb"):
                m_dav = cohort_cache["models"]["Davies_GKSL"]
                m_rn = cohort_cache["models"]["RateNorm"]
                m_nn = cohort_cache["models"]["ClassHop_NN"]
                m_gt = cohort_cache["models"]["GT_Strand_Count"]
                print(
                    f"    {cid:40s} (n={n_cases:4d}, bins={len(uniq_bins):4d}) | "
                    f"Dav={m_dav['matched_concordance']:.4f} [{m_dav['concordance_block5kb_ci95_lo']:.4f},{m_dav['concordance_block5kb_ci95_hi']:.4f}] "
                    f"(reg={m_dav['region_weighted_concordance']:.4f}) | "
                    f"d(RN)={m_rn['delta_Davies_minus_model']:+.4f} [{m_rn['delta_block5kb_ci95_lo']:+.4f},{m_rn['delta_block5kb_ci95_hi']:+.4f}] | "
                    f"d(NN)={m_nn['delta_Davies_minus_model']:+.4f} | "
                    f"GT={m_gt['matched_concordance']:.4f} (reg={m_gt['region_weighted_concordance']:.4f})"
                )

            # Repeat & density stratification for key cohorts
            if cid in strat_cohorts:
                plot_cache["stratified"][split_id][cid] = {}
                strata_defs = [
                    ("All", np.ones(n_cases, dtype=bool)),
                    ("GT_Repeat", d["is_gt_repeat"]),
                    ("Low_Complexity", d["is_low_complexity"]),
                    ("Non_Repetitive", d["is_non_rep"]),
                    ("Singleton_5kb", d["is_singleton_5kb"]),
                    ("Singleton_NonRep", d["is_singleton_nonrep"]),
                ]
                for st_name, st_mask in strata_defs:
                    st_idx = np.where(st_mask)[0]
                    if len(st_idx) < 10:
                        continue
                    s_bins = bin_ids[st_idx]
                    u_sb, inv_sb, cnt_sb, boot_sb = make_block_boot_weights(s_bins, rng, N_BOOT)
                    dav_s = dav_conc[st_idx]
                    st_cache = {"n_cases": int(len(st_idx)), "n_5kb_bins": int(len(u_sb)), "models": {}}
                    for m in strat_models:
                        cm_s = conc_map[m][st_idx]
                        bs_s = block_bootstrap_stats(cm_s - 0.5, inv_sb, cnt_sb, boot_sb)
                        if m == "Davies_GKSL":
                            ds_est = ds_lo = ds_hi = 0.0
                            ds_tail = 1.0
                        else:
                            dbs_s = block_bootstrap_stats(dav_s - cm_s, inv_sb, cnt_sb, boot_sb)
                            ds_est, ds_lo, ds_hi, ds_tail = (
                                dbs_s["est_case"], dbs_s["lo_case"], dbs_s["hi_case"], dbs_s["tail_case"]
                            )
                        srow = {
                            "split_id": split_id,
                            "cohort_id": cid,
                            "stratum": st_name,
                            "n_cases": int(len(st_idx)),
                            "n_5kb_bins": int(len(u_sb)),
                            "model": m,
                            "matched_concordance": bs_s["est_case"] + 0.5,
                            "ci95_lo": bs_s["lo_case"] + 0.5,
                            "ci95_hi": bs_s["hi_case"] + 0.5,
                            "region_weighted_concordance": bs_s["est_reg"] + 0.5,
                            "delta_Davies_minus_model": ds_est,
                            "delta_ci95_lo": ds_lo,
                            "delta_ci95_hi": ds_hi,
                            "delta_boot_tail": ds_tail,
                        }
                        strat_rows.append(srow)
                        st_cache["models"][m] = srow
                    plot_cache["stratified"][split_id][cid][st_name] = st_cache

    disc_df = pd.DataFrame(disc_rows)
    disc_df.to_csv(DATA_DIR / "m6_human_8oxog_model_discrimination.csv", index=False)
    strat_df = pd.DataFrame(strat_rows)
    strat_df.to_csv(DATA_DIR / "m6_human_8oxog_stratified_analysis.csv", index=False)

    # Print key Non-Repetitive & Exact-G+T highlights
    print("\n--- Step 3B: Repeat/Density Stratification Highlights (3/3 3-mer+GC & 3/3 3-mer+GC+GT) ---")
    for sp in ("chr22_discovery", "chr21_chr20_unseen_pooled"):
        for cid in ("3of3_exact_3mer_exactGC_same5kb", "3of3_exact_3mer_exactGC_exactGT_same5kb"):
            for st in ("All", "GT_Repeat", "Non_Repetitive", "Singleton_5kb", "Singleton_NonRep"):
                sub = strat_df[(strat_df["split_id"] == sp) & (strat_df["cohort_id"] == cid) & (strat_df["stratum"] == st)].set_index("model")
                if sub.empty:
                    continue
                n_c = int(sub.loc["Davies_GKSL", "n_cases"])
                print(
                    f"  {sp:25s} | {cid[5:26]:21s} | {st:16s} (n={n_c:4d}) | "
                    f"Dav={sub.loc['Davies_GKSL','matched_concordance']:.4f} "
                    f"RN={sub.loc['RateNorm','matched_concordance']:.4f} "
                    f"NN={sub.loc['ClassHop_NN','matched_concordance']:.4f} "
                    f"GT={sub.loc['GT_Strand_Count','matched_concordance']:.4f} | "
                    f"d(Dav-GT)={sub.loc['GT_Strand_Count','delta_Davies_minus_model']:+.4f} "
                    f"[{sub.loc['GT_Strand_Count','delta_ci95_lo']:+.4f},{sub.loc['GT_Strand_Count','delta_ci95_hi']:+.4f}]"
                )

    # -------------------------------------------------------------------------
    # STEP 4: Overlap-Free 1 Mb Block 5-Fold CV & Frozen chr22 -> chr21/chr20 Transfer
    # -------------------------------------------------------------------------
    print("\n--- Step 4: Overlap-Free 1 Mb Block CV (+/-40 bp & exact string) & Frozen Cross-Chr Transfer ---")
    cv_rows = []
    cv_cohorts = [
        "3of3_exact_3mer_same5kb",
        "3of3_exact_3mer_exactGC_same5kb",
        "2plus3_exact_3mer_exactGC_same5kb",
        "3of3_exact_5mer_same5kb",
        "3of3_exact_3mer_exactGC_exactGT_same5kb",
    ]

    # Pre-encode feature matrices per chromosome & cohort
    def get_feat_mats(bnd: dict, cid: str):
        d = bnd["cohorts"][cid]
        c_idx = np.array([seq_to_idx[s] for s in d["cases_seq"]], dtype=int)
        k_idx = np.array([seq_to_idx[s] for s in d["ctrls_seq"]], dtype=int)
        dav_c = np.log(np.maximum(1e-12, u_scores["Davies_GKSL"][c_idx]))[:, None].astype(np.float32)
        dav_k = np.log(np.maximum(1e-12, u_scores["Davies_GKSL"][k_idx]))[:, None].astype(np.float32)
        Xpos_c = encode_positional_features(d["cases_seq"])
        Xpos_k = encode_positional_features(d["ctrls_seq"])
        Xbd_c = encode_base_dinuc_features(d["cases_seq"])
        Xbd_k = encode_base_dinuc_features(d["ctrls_seq"])
        return {
            "Base_Dinuc_Counts": (Xbd_c, Xbd_k),
            "Position_Only": (Xpos_c, Xpos_k),
            "Position_plus_logDavies": (np.hstack([Xpos_c, dav_c]), np.hstack([Xpos_k, dav_k])),
            "logDavies_Raw": (u_scores["Davies_GKSL"][c_idx], u_scores["Davies_GKSL"][k_idx]),
        }

    for cid in cv_cohorts:
        # 4A. Within-chr22 overlap-free 1 Mb block 5-fold CV (All and Non_Repetitive)
        d22 = b_chr22["cohorts"][cid]
        f22 = get_feat_mats(b_chr22, cid)
        for st_name, st_mask in [("All", np.ones(len(d22["cases_seq"]), dtype=bool)), ("Non_Repetitive", d22["is_non_rep"])]:
            if int(np.sum(st_mask)) < 80:
                continue
            oof_bd, bins_bd = run_overlap_free_1mb_cv(
                d22["cases_seq"], d22["ctrls_seq"], d22["case_pos"], d22["ctrl_pos"], d22["offsets"],
                f22["Base_Dinuc_Counts"][0], f22["Base_Dinuc_Counts"][1], st_mask
            )
            oof_pos, bins_pos = run_overlap_free_1mb_cv(
                d22["cases_seq"], d22["ctrls_seq"], d22["case_pos"], d22["ctrl_pos"], d22["offsets"],
                f22["Position_Only"][0], f22["Position_Only"][1], st_mask
            )
            oof_pos_dav, bins_pd = run_overlap_free_1mb_cv(
                d22["cases_seq"], d22["ctrls_seq"], d22["case_pos"], d22["ctrl_pos"], d22["offsets"],
                f22["Position_plus_logDavies"][0], f22["Position_plus_logDavies"][1], st_mask
            )
            # Zero-refit Davies_GKSL on exact same cases
            dav_all_c, _ = compute_matched_concordance_per_case(
                f22["logDavies_Raw"][0], f22["logDavies_Raw"][1], d22["offsets"]
            )
            dav_sub = dav_all_c[st_mask]

            _, inv_cv, cnt_cv, boot_cv = make_block_boot_weights(bins_pos, rng, N_BOOT)
            bs_bd = block_bootstrap_stats(oof_bd - 0.5, inv_cv, cnt_cv, boot_cv)
            bs_pos = block_bootstrap_stats(oof_pos - 0.5, inv_cv, cnt_cv, boot_cv)
            bs_pd = block_bootstrap_stats(oof_pos_dav - 0.5, inv_cv, cnt_cv, boot_cv)
            bs_add = block_bootstrap_stats(oof_pos_dav - oof_pos, inv_cv, cnt_cv, boot_cv)
            bs_dav = block_bootstrap_stats(dav_sub - 0.5, inv_cv, cnt_cv, boot_cv)

            row_cv = {
                "evaluation": "Within_chr22_1Mb_5fold_CV_OverlapFree",
                "cohort_id": cid,
                "stratum": st_name,
                "n_cases": int(len(oof_pos)),
                "n_5kb_bins": int(bs_pos["n_bins"]),
                "zero_refit_Davies_C": bs_dav["est_case"] + 0.5,
                "base_dinuc_C": bs_bd["est_case"] + 0.5,
                "position_only_C": bs_pos["est_case"] + 0.5,
                "position_only_ci95_lo": bs_pos["lo_case"] + 0.5,
                "position_only_ci95_hi": bs_pos["hi_case"] + 0.5,
                "position_plus_Davies_C": bs_pd["est_case"] + 0.5,
                "position_plus_Davies_ci95_lo": bs_pd["lo_case"] + 0.5,
                "position_plus_Davies_ci95_hi": bs_pd["hi_case"] + 0.5,
                "added_C_Davies_over_Position": bs_add["est_case"],
                "added_C_ci95_lo": bs_add["lo_case"],
                "added_C_ci95_hi": bs_add["hi_case"],
                "added_C_boot_tail": bs_add["tail_case"],
            }
            cv_rows.append(row_cv)
            print(
                f"  CV chr22 | {cid[5:26]:21s} | {st_name:14s} (n={len(oof_pos):4d}) | "
                f"Dav={row_cv['zero_refit_Davies_C']:.4f} | BD={row_cv['base_dinuc_C']:.4f} | "
                f"Pos={row_cv['position_only_C']:.4f} | Pos+Dav={row_cv['position_plus_Davies_C']:.4f} | "
                f"Added={row_cv['added_C_Davies_over_Position']:+.4f} [{row_cv['added_C_ci95_lo']:+.4f},{row_cv['added_C_ci95_hi']:+.4f}]"
            )

        # 4B. Frozen chr22-trained logistic models evaluated ZERO-REFIT on unseen chr21, chr20, and pooled
        train_all_22 = np.ones(len(d22["cases_seq"]), dtype=bool)
        clf_bd_22 = fit_pairwise_logistic(f22["Base_Dinuc_Counts"][0], f22["Base_Dinuc_Counts"][1], d22["offsets"], train_all_22)
        clf_pos_22 = fit_pairwise_logistic(f22["Position_Only"][0], f22["Position_Only"][1], d22["offsets"], train_all_22)
        clf_pd_22 = fit_pairwise_logistic(f22["Position_plus_logDavies"][0], f22["Position_plus_logDavies"][1], d22["offsets"], train_all_22)

        for tgt_name, tgt_bnd in [
            ("Frozen_chr22_to_unseen_chr21", b_chr21),
            ("Frozen_chr22_to_unseen_chr20", b_chr20),
            ("Frozen_chr22_to_unseen_chr21_chr20_pooled", b_unseen_pool),
        ]:
            dt = tgt_bnd["cohorts"][cid]
            ft = get_feat_mats(tgt_bnd, cid)
            all_idx = np.arange(len(dt["cases_seq"]), dtype=int)
            c_bd_t = score_pairwise_logistic(clf_bd_22, ft["Base_Dinuc_Counts"][0], ft["Base_Dinuc_Counts"][1], dt["offsets"], all_idx)
            c_pos_t = score_pairwise_logistic(clf_pos_22, ft["Position_Only"][0], ft["Position_Only"][1], dt["offsets"], all_idx)
            c_pd_t = score_pairwise_logistic(clf_pd_22, ft["Position_plus_logDavies"][0], ft["Position_plus_logDavies"][1], dt["offsets"], all_idx)
            c_dav_t, _ = compute_matched_concordance_per_case(ft["logDavies_Raw"][0], ft["logDavies_Raw"][1], dt["offsets"])

            for st_name, st_mask in [("All", np.ones(len(dt["cases_seq"]), dtype=bool)), ("Non_Repetitive", dt["is_non_rep"])]:
                if int(np.sum(st_mask)) < 40:
                    continue
                _, inv_t, cnt_t, boot_t = make_block_boot_weights(dt["bin_ids"][st_mask], rng, N_BOOT)
                bs_bd = block_bootstrap_stats(c_bd_t[st_mask] - 0.5, inv_t, cnt_t, boot_t)
                bs_pos = block_bootstrap_stats(c_pos_t[st_mask] - 0.5, inv_t, cnt_t, boot_t)
                bs_pd = block_bootstrap_stats(c_pd_t[st_mask] - 0.5, inv_t, cnt_t, boot_t)
                bs_add = block_bootstrap_stats((c_pd_t - c_pos_t)[st_mask], inv_t, cnt_t, boot_t)
                bs_dav = block_bootstrap_stats(c_dav_t[st_mask] - 0.5, inv_t, cnt_t, boot_t)

                row_tr = {
                    "evaluation": tgt_name,
                    "cohort_id": cid,
                    "stratum": st_name,
                    "n_cases": int(np.sum(st_mask)),
                    "n_5kb_bins": int(bs_pos["n_bins"]),
                    "zero_refit_Davies_C": bs_dav["est_case"] + 0.5,
                    "base_dinuc_C": bs_bd["est_case"] + 0.5,
                    "position_only_C": bs_pos["est_case"] + 0.5,
                    "position_only_ci95_lo": bs_pos["lo_case"] + 0.5,
                    "position_only_ci95_hi": bs_pos["hi_case"] + 0.5,
                    "position_plus_Davies_C": bs_pd["est_case"] + 0.5,
                    "position_plus_Davies_ci95_lo": bs_pd["lo_case"] + 0.5,
                    "position_plus_Davies_ci95_hi": bs_pd["hi_case"] + 0.5,
                    "added_C_Davies_over_Position": bs_add["est_case"],
                    "added_C_ci95_lo": bs_add["lo_case"],
                    "added_C_ci95_hi": bs_add["hi_case"],
                    "added_C_boot_tail": bs_add["tail_case"],
                }
                cv_rows.append(row_tr)
                if tgt_name == "Frozen_chr22_to_unseen_chr21_chr20_pooled" and cid in (
                    "3of3_exact_3mer_exactGC_same5kb",
                    "2plus3_exact_3mer_exactGC_same5kb",
                    "3of3_exact_3mer_exactGC_exactGT_same5kb",
                ):
                    print(
                        f"  XFER21+20| {cid[5:26]:21s} | {st_name:14s} (n={row_tr['n_cases']:4d}) | "
                        f"Dav={row_tr['zero_refit_Davies_C']:.4f} | Pos={row_tr['position_only_C']:.4f} | "
                        f"Pos+Dav={row_tr['position_plus_Davies_C']:.4f} | "
                        f"Added={row_tr['added_C_Davies_over_Position']:+.4f} [{row_tr['added_C_ci95_lo']:+.4f},{row_tr['added_C_ci95_hi']:+.4f}]"
                    )

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(DATA_DIR / "m6_human_8oxog_sequence_cv_and_transfer.csv", index=False)
    plot_cache["cv_and_transfer"] = cv_rows
    (DATA_DIR / "m6_plot_cache.json").write_text(json.dumps(plot_cache, indent=2), encoding="utf-8")

    # -------------------------------------------------------------------------
    # STEP 5: Certification Checks C20-C22 & Update Master Summary JSON
    # -------------------------------------------------------------------------
    t3gc_22 = disc_df[(disc_df["split_id"] == "chr22_discovery") & (disc_df["cohort_id"] == "3of3_exact_3mer_exactGC_same5kb")].set_index("model")
    d3gc_22 = disc_df[(disc_df["split_id"] == "chr22_discovery") & (disc_df["cohort_id"] == "2plus3_exact_3mer_exactGC_same5kb")].set_index("model")
    t3gcgt_22 = disc_df[(disc_df["split_id"] == "chr22_discovery") & (disc_df["cohort_id"] == "3of3_exact_3mer_exactGC_exactGT_same5kb")].set_index("model")

    t3gc_un = disc_df[(disc_df["split_id"] == "chr21_chr20_unseen_pooled") & (disc_df["cohort_id"] == "3of3_exact_3mer_exactGC_same5kb")].set_index("model")
    d3gc_un = disc_df[(disc_df["split_id"] == "chr21_chr20_unseen_pooled") & (disc_df["cohort_id"] == "2plus3_exact_3mer_exactGC_same5kb")].set_index("model")
    t3gcgt_un = disc_df[(disc_df["split_id"] == "chr21_chr20_unseen_pooled") & (disc_df["cohort_id"] == "3of3_exact_3mer_exactGC_exactGT_same5kb")].set_index("model")

    # C20: Zero-refit Glauber Davies_GKSL exceeds 0.50 (5 kb block 95% CI > 0.50) and beats
    #      Boltzmann_Eq, Flank_NoGG, and Legacy_HakenStrobl_v1 (5 kb block CI > 0) on chr22
    #      and replicates above 0.50 on unseen chr21+chr20 (both 3/3 and >=2/3 GC-matched)
    c20_ok = bool(
        (t3gc_22.loc["Davies_GKSL", "concordance_block5kb_ci95_lo"] > 0.53)
        and (t3gc_22.loc["Boltzmann_Eq", "delta_block5kb_ci95_lo"] > 0.0)
        and (t3gc_22.loc["Flank_NoGG", "delta_block5kb_ci95_lo"] > 0.0)
        and (t3gc_22.loc["Legacy_HakenStrobl_v1", "delta_block5kb_ci95_lo"] > 0.0)
        and (d3gc_22.loc["Davies_GKSL", "concordance_block5kb_ci95_lo"] > 0.52)
        and (d3gc_22.loc["RateNorm", "delta_block5kb_ci95_lo"] > 0.0)
        and (d3gc_22.loc["Boltzmann_Eq", "delta_block5kb_ci95_lo"] > 0.0)
        and (d3gc_22.loc["Legacy_HakenStrobl_v1", "delta_block5kb_ci95_lo"] > 0.0)
    )

    # C21: Cellular G4 motif depletion replicates on all three chromosomes individually
    #      (chr22, unseen chr21, unseen chr20; all OR < 0.55, Fisher p < 1e-10) and pooled
    #      3-chromosome >=2/3 5'-GG/3'-GG polarity exceeds 1.4 (p < 1e-10), while chr21
    #      polarity heterogeneity is explicitly reported in m6_human_8oxog_gse272366_context.csv
    c21_ok = bool(
        all(
            (ctx_stats_cache[c]["dual_g4_OR"] < 0.55)
            and (ctx_stats_cache[c]["dual_g4_p"] < 1e-10)
            for c in ("chr22", "chr21", "chr20")
        )
        and (ctx_stats_cache["chr22_21_20_pooled"]["dual_5p_3p_OR"] > 1.4)
        and (ctx_stats_cache["chr22_21_20_pooled"]["dual_5p_3p_p"] < 1e-10)
    )

    # C22: Frozen external validation on unseen chr21 + chr20 replicates above-chance
    #      Glauber Davies_GKSL discrimination (5 kb block 95% CI > 0.50 in both 3/3 & >=2/3 GC-matched)
    #      and beats Boltzmann_Eq and Legacy_HakenStrobl_v1
    c22_ok = bool(
        (t3gc_un.loc["Davies_GKSL", "concordance_block5kb_ci95_lo"] > 0.53)
        and (d3gc_un.loc["Davies_GKSL", "concordance_block5kb_ci95_lo"] > 0.52)
        and (t3gc_un.loc["Boltzmann_Eq", "delta_block5kb_ci95_lo"] > 0.0)
        and (d3gc_un.loc["RateNorm", "delta_block5kb_ci95_lo"] > 0.0)
        and (d3gc_un.loc["Legacy_HakenStrobl_v1", "delta_block5kb_ci95_lo"] > 0.0)
    )

    master_path = DATA_DIR / "polb_oqs_master_summary.json"
    master = json.loads(master_path.read_text(encoding="utf-8")) if master_path.exists() else {"checks": {}}

    # Remove any legacy C20/C21 keys before writing v3.0.0 checks
    for old_k in [k for k in list(master["checks"].keys()) if k.startswith(("C20_", "C21_", "C22_"))]:
        master["checks"].pop(old_k, None)

    master["checks"]["C20_Module6_GSE272366_chr22_Glauber_5kb_block_bootstrap"] = c20_ok
    master["checks"]["C21_Module6_GSE272366_G4_depletion_all3chr_and_pooled_5pGG"] = c21_ok
    master["checks"]["C22_Module6_GSE272366_frozen_unseen_chr21_chr20_replication"] = c22_ok

    master["m6_bath_law"] = "glauber_eq_S4"
    master["m6_chr22_total_refG_hits"] = int(b_chr22["meta"]["total_unique_refG_sites"])
    master["m6_chr21_total_refG_hits"] = int(b_chr21["meta"]["total_unique_refG_sites"])
    master["m6_chr20_total_refG_hits"] = int(b_chr20["meta"]["total_unique_refG_sites"])
    master["m6_migration_chr22_t3gc_all_mean_bp"] = float(dist_stats_chr22_t3gc["mean_migration_bp"])
    master["m6_migration_chr22_t3gc_nonrep_mean_bp"] = float(dist_stats_chr22_nonrep["mean_migration_bp"])
    master["m6_chr22_t3gc_Davies_conc"] = float(t3gc_22.loc["Davies_GKSL", "matched_concordance"])
    master["m6_chr22_t3gc_Davies_reg_conc"] = float(t3gc_22.loc["Davies_GKSL", "region_weighted_concordance"])
    master["m6_chr22_t3gc_GT_conc"] = float(t3gc_22.loc["GT_Strand_Count", "matched_concordance"])
    master["m6_chr22_t3gc_GT_reg_conc"] = float(t3gc_22.loc["GT_Strand_Count", "region_weighted_concordance"])
    master["m6_chr22_t3gcgt_Davies_conc"] = float(t3gcgt_22.loc["Davies_GKSL", "matched_concordance"])
    master["m6_chr22_d3gc_Davies_conc"] = float(d3gc_22.loc["Davies_GKSL", "matched_concordance"])
    master["m6_unseen_t3gc_Davies_conc"] = float(t3gc_un.loc["Davies_GKSL", "matched_concordance"])
    master["m6_unseen_t3gc_Davies_reg_conc"] = float(t3gc_un.loc["Davies_GKSL", "region_weighted_concordance"])
    master["m6_unseen_t3gc_GT_conc"] = float(t3gc_un.loc["GT_Strand_Count", "matched_concordance"])
    master["m6_unseen_t3gc_GT_reg_conc"] = float(t3gc_un.loc["GT_Strand_Count", "region_weighted_concordance"])
    master["m6_unseen_t3gcgt_Davies_conc"] = float(t3gcgt_un.loc["Davies_GKSL", "matched_concordance"])
    master["m6_unseen_d3gc_Davies_conc"] = float(d3gc_un.loc["Davies_GKSL", "matched_concordance"])

    n_pass = sum(1 for v in master["checks"].values() if v)
    n_tot = len(master["checks"])
    master["all_checks_passed"] = (n_pass == n_tot)
    master["total_checks_passed"] = n_pass
    master["total_checks"] = n_tot
    master["passed_count"] = f"{n_pass}/{n_tot}"
    master_path.write_text(json.dumps(master, indent=2), encoding="utf-8")

    print("\n=== MODULE 6 CERTIFICATION AUDIT (C20-C22) ===")
    print(f"  C20_Module6_GSE272366_chr22_Glauber_5kb_block_bootstrap: {'PASS' if c20_ok else 'FAIL'}")
    print(f"  C21_Module6_GSE272366_G4_depletion_all3chr_and_pooled_5pGG: {'PASS' if c21_ok else 'FAIL'}")
    print(f"  C22_Module6_GSE272366_frozen_unseen_chr21_chr20_replication: {'PASS' if c22_ok else 'FAIL'}")
    print(f"TOTAL MASTER CHECKS: {n_pass}/{n_tot} PASSED (elapsed {time.time() - t0:.1f}s)")
    if not (c20_ok and c21_ok and c22_ok):
        sys.exit(1)


if __name__ == "__main__":
    main()
