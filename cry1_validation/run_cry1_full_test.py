#!/usr/bin/env python3
"""
Human CRY1 (Cryptochrome Circadian Regulator 1; GRCh38 NC_000012.12, minus strand)
Complete Application of the Paper's Open-Quantum DNA Timekeeping Framework:
  - Tier 1-3 CRY1 Gene-Scale & CDS Odometer Budget
  - Sequence-Resolved GKSL pi-Stack DNA Circuits across 6 native 60 bp CRY1 loci
  - Real vs. Fake Controls (N=200 strand-balanced GC-matched duplex, Eulerian dinuc,
    mononuc, and exact uncoupled null t_nn=0)
  - 8-Condition (17 Sub-Condition) External-Signal Include/Exclude Ablation (S0-S7)
  - Non-Local 5-30 bp Single-Site Circuit-Breaker & Mismatch Rewiring
  - Publication-Grade 3-Panel Figure (PNG + SVG)

Imports the exact certified solver from scripts/run_dna_circuit_and_ltee_module5.py
with ZERO parameter changes (SEED = 20261225).
"""

import json
import math
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Import exact certified Module 5 functions without modifying any physical parameter
REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = Path(os.environ.get("POLB_OUT_DIR", str(REPO_ROOT))).resolve()
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import run_dna_circuit_and_ltee_module5 as m5

OUT_DIR = OUT_ROOT / "cry1_validation"
ASSETS_DIR = OUT_ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
INPUTS_CRY1 = REPO_ROOT / "inputs" / "cry1"

SEED = 20261225
N_SHUF = 200
SEQ_STOP = 107098549   # 1-based chr12 coordinate of index 0 in sense FASTA
SEQ_START = 106990364
TSS_IDX = 5000         # Verified exact match to NM_004075.5 5' end (chr12:107093549)


def load_cry1_sense_seq():
    txt = (INPUTS_CRY1 / "CRY1_GRCh38_NC_000012_12_sense.fasta").read_text(encoding="utf-8")
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip() and not ln.startswith(">")]
    return "".join(lines).upper()


def idx_to_chr12(start_idx: int, end_idx_excl: int) -> str:
    # Minus strand: start_idx -> higher chr coord, end_idx_excl - 1 -> lower chr coord
    c_hi = SEQ_STOP - start_idx
    c_lo = SEQ_STOP - (end_idx_excl - 1)
    return f"NC_000012.12:{c_lo}-{c_hi} (-)"


def extract_60bp_centered(seq: str, center_idx: int) -> tuple[str, int, int]:
    s = max(0, center_idx - 30)
    e = s + 60
    return seq[s:e], s, e


def run_ablation_suite(seq: str, gksl_res: dict, ms: dict, ciss_df: pd.DataFrame, env_df: pd.DataFrame, target_id: str, target_label: str):
    """Run exact 17-subcondition S0-S7 external-signal include/exclude ablation matrix."""
    conditions = [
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
    rows = []
    s0_val = None
    for cid, clbl, cmode, mmode, cenv, nulls in conditions:
        out = m5.compute_sequence_mutation_profile(
            seq, gksl_res, ms, ciss_df, env_df,
            circadian_mode=cmode,
            magnetic_mode=mmode,
            cosmic_env=cenv,
            include_excluded_nulls=nulls,
            years=90.0,
            cohort_cells=1.0e6,
        )
        cum90 = float(out["total_cum90"])
        if s0_val is None:
            s0_val = cum90
        rel_pct = 100.0 * (cum90 - s0_val) / s0_val
        site_c = out["site_cum90"]
        peak_i = int(np.argmax(site_c))
        rows.append({
            "target_id": target_id,
            "target_label": target_label,
            "condition_id": cid,
            "condition_label": clbl,
            "g4_sites": int(np.sum(gksl_res["g4_mask"])),
            "cum90_muts_per1M_cells": cum90,
            "delta_vs_S0_per1M": cum90 - s0_val,
            "rel_shift_vs_S0_pct": rel_pct,
            "bits_per_1M_cells_yr": float(out["bits_per_cohort_yr"]),
            "hotspot_gini": m5.gini_coefficient(site_c),
            "peak_site_1idx": peak_i + 1,
            "peak_site_share_pct": 100.0 * float(site_c[peak_i] / np.sum(site_c)),
        })
    return rows


def main():
    rng = np.random.default_rng(SEED)
    seq_full = load_cry1_sense_seq()
    ms, ciss_df, env_df, _ = m5.load_certified_tier123_params()
    with open(INPUTS_CRY1 / "NP_004066_1.json", "r", encoding="utf-8") as fh:
        prot_rec = json.load(fh)[0]
    with open(INPUTS_CRY1 / "NM_004075_5.json", "r", encoding="utf-8") as fh:
        mrna_rec = json.load(fh)[0]
    prot_seq = prot_rec["sequence"].upper()

    # 1. Inspect CRY1 protein Trp-triad / FAD domain residues (human Clade B cryptochrome)
    trp_positions = [i + 1 for i, aa in enumerate(prot_seq) if aa == "W"]
    print(f"=== HUMAN CRY1 PROTEIN AUDIT (NP_004066.1, {len(prot_seq)} aa) ===")
    print(f"Total Trp (W) residues: {len(trp_positions)}; positions: {trp_positions}")
    for pos in [320, 374, 390, 397, 399]:
        if pos <= len(prot_seq):
            print(f"  pos {pos}: {prot_seq[pos-4:pos+3]} (center={prot_seq[pos-1]})")

    # 2. Identify the 6 authentic 60 bp human CRY1 loci directly from NC_000012.12
    pat_g = re.compile(r"G{3,}[ACGT]{1,7}G{3,}[ACGT]{1,7}G{3,}[ACGT]{1,7}G{3,}")
    pat_c = re.compile(r"C{3,}[ACGT]{1,7}C{3,}[ACGT]{1,7}C{3,}[ACGT]{1,7}C{3,}")
    intron1_g4s = []
    for st, pat in [("+", pat_g), ("-", pat_c)]:
        for m in pat.finditer(seq_full, 5746, 76357):
            intron1_g4s.append((m.start(), m.end(), st, m.group(0)))
    intron1_g4s.sort()
    print(f"\nIntron 1 G4 motifs ({len(intron1_g4s)}):")
    for g in intron1_g4s:
        print(f"  relTSS={g[0]-TSS_IDX:+d}..{g[1]-TSS_IDX:+d} strand={g[2]} len={g[1]-g[0]} {g[3]}")

    at_best_idx = None
    for idx in range(15000, 25000, 60):
        w = seq_full[idx : idx + 60]
        gc = (w.count("G") + w.count("C")) / 60.0
        if 0.17 <= gc <= 0.22 and not np.any(m5.find_g4_mask(w)):
            at_best_idx = idx + 30
            break

    loci_specs = [
        ("CRY1_L1_ProxProm_G4", "CRY1 Proximal Promoter G4 (-445 bp)", TSS_IDX - 445),
        ("CRY1_L2_DistalProm_SuperG4", "CRY1 Distal Promoter Super-G4 (-4895 bp)", TSS_IDX - 4895),
        ("CRY1_L3_Prom_Ebox", "CRY1 Promoter E-box CACGTG (-2166 bp)", TSS_IDX - 2163),
        ("CRY1_L4_Intron1_G4", "CRY1 Intron 1 G4 Element", (intron1_g4s[0][0] + intron1_g4s[0][1]) // 2),
        ("CRY1_L5_Exon7_FAD_Coding", "CRY1 Exon 7 Coding (FAD Pocket)", (98687 + 98999) // 2),
        ("CRY1_L6_Intron1_AT_Ctrl", "CRY1 Intron 1 AT-Rich Control", at_best_idx),
    ]

    print("\n=== AUTHENTIC 60 bp HUMAN CRY1 LOCI (UNTRUNCATED) ===")
    loci_data = []
    for lid, lbl, ctr in loci_specs:
        s60, s_i, e_i = extract_60bp_centered(seq_full, ctr)
        coord = idx_to_chr12(s_i, e_i)
        rel_lo, rel_hi = s_i - TSS_IDX, e_i - TSS_IDX - 1
        gc = 100.0 * (s60.count("G") + s60.count("C")) / 60.0
        g_cnt, c_cnt = s60.count("G"), s60.count("C")
        g4_n = int(np.sum(m5.find_g4_mask(s60)))
        print(f"{lid:28s} | {coord:30s} | relTSS {rel_lo:+7d}..{rel_hi:+7d} | GC={gc:4.1f}% (G={g_cnt:2d},C={c_cnt:2d}) | G4={g4_n:2d}")
        print(f"   5'-{s60}-3'")
        loci_data.append({
            "locus_id": lid,
            "label": lbl,
            "coord": coord,
            "rel_tss": f"{rel_lo:+d}..{rel_hi:+d}",
            "seq": s60,
        })

    # 3. Tier 1-3 Gene-Scale & CDS Odometer Budget for human CRY1
    gene_len_bp = 107093857 - 106991364 + 1  # 102,494 bp
    cds_len_bp = len(prot_seq) * 3 + 3       # 1,761 bp
    r0_per_bp_yr = ms["polb_ref_sSNVs_yr_total"] / 6.0e9
    r0_oqs_per_bp_yr = ms["polb_ref_sSNVs_yr_OQS_taut"] / 6.0e9
    gene_90yr_1M = r0_per_bp_yr * gene_len_bp * 90.0 * 1.0e6
    gene_oqs_90yr_1M = r0_oqs_per_bp_yr * gene_len_bp * 90.0 * 1.0e6
    cds_90yr_1M = r0_per_bp_yr * cds_len_bp * 90.0 * 1.0e6
    cds_oqs_90yr_1M = r0_oqs_per_bp_yr * cds_len_bp * 90.0 * 1.0e6
    print("\n=== TIER 1-3 HUMAN CRY1 GENE-SCALE ODOMETER (90 yr, 10^6 neurons) ===")
    print(f"Whole CRY1 gene ({gene_len_bp:,} bp): {gene_90yr_1M:,.1f} POLB sSNVs ({gene_oqs_90yr_1M:,.1f} OQS tautomer) / 10^6 neurons / 90 yr")
    print(f"CRY1 CDS ({cds_len_bp:,} bp): {cds_90yr_1M:,.1f} POLB sSNVs ({cds_oqs_90yr_1M:,.1f} OQS tautomer) / 10^6 neurons / 90 yr")

    # 4. Run Exact GKSL Circuit + Real-vs-Fake Permutation Controls (N=200) across all 6 loci
    rvf_rows = []
    ablation_rows = []
    gksl_cache = {}
    max_prob_err = 0.0
    min_eig_all = 1.0

    for item in loci_data:
        lid = item["locus_id"]
        seq = item["seq"]
        res_real = m5.solve_gksl_hole_transport(seq, band_width=5, check_psd=True)
        res_unc = m5.solve_gksl_hole_transport(seq, uncoupled_null=True, band_width=0)
        gksl_cache[lid] = res_real
        max_prob_err = max(max_prob_err, res_real["prob_sum_err"])
        min_eig_all = min(min_eig_all, res_real["min_eig_norm"])

        g4_mask = res_real["g4_mask"]
        real_g4_sites = int(np.sum(g4_mask))
        real_g4_share = float(np.sum(res_real["P_trap"][g4_mask])) if real_g4_sites > 0 else 0.0
        unc_g4_share = float(np.sum(res_unc["P_trap"][g4_mask])) if real_g4_sites > 0 else 0.0
        real_gini = m5.gini_coefficient(res_real["P_trap"])
        real_top5 = float(np.sum(np.sort(res_real["P_trap"])[-5:]))
        real_peak = float(np.max(res_real["P_trap"]))

        # Real S0, S2a (+50uT), S6 (Full Earth)
        s0_real = m5.compute_sequence_mutation_profile(seq, res_real, ms, ciss_df, env_df, "flat", "off", "none")["total_cum90"]
        s2a_real = m5.compute_sequence_mutation_profile(seq, res_real, ms, ciss_df, env_df, "flat", "earth_50uT", "none")["total_cum90"]
        s6_real = m5.compute_sequence_mutation_profile(seq, res_real, ms, ciss_df, env_df, "aged_0_90", "earth_50uT", "Sea_Level_0m")["total_cum90"]
        real_s2a_pct = 100.0 * (s2a_real - s0_real) / s0_real

        gc_bal_g4, gc_bal_s2a = [], []
        dinuc_g4, dinuc_s2a, dinuc_gini, dinuc_top5 = [], [], [], []
        mono_g4 = []
        g4_free_fake_seq = None
        g4_free_fake_res = None

        for _ in range(N_SHUF):
            f_gc = m5.strand_balanced_gc_fake(seq, rng)
            r_gc = m5.solve_gksl_hole_transport(f_gc, band_width=5)
            gm_gc = r_gc["g4_mask"]
            gc_bal_g4.append(float(np.sum(r_gc["P_trap"][gm_gc])) if np.any(gm_gc) else 0.0)
            s0_f = m5.compute_sequence_mutation_profile(f_gc, r_gc, ms, ciss_df, env_df, "flat", "off", "none")["total_cum90"]
            s2_f = m5.compute_sequence_mutation_profile(f_gc, r_gc, ms, ciss_df, env_df, "flat", "earth_50uT", "none")["total_cum90"]
            gc_bal_s2a.append(100.0 * (s2_f - s0_f) / s0_f)

            f_dn = m5.dinucleotide_shuffle(seq, rng)
            r_dn = m5.solve_gksl_hole_transport(f_dn, band_width=5)
            gm_dn = r_dn["g4_mask"]
            dinuc_g4.append(float(np.sum(r_dn["P_trap"][gm_dn])) if np.any(gm_dn) else 0.0)
            dinuc_gini.append(m5.gini_coefficient(r_dn["P_trap"]))
            dinuc_top5.append(float(np.sum(np.sort(r_dn["P_trap"])[-5:])))
            s0_d = m5.compute_sequence_mutation_profile(f_dn, r_dn, ms, ciss_df, env_df, "flat", "off", "none")["total_cum90"]
            s2_d = m5.compute_sequence_mutation_profile(f_dn, r_dn, ms, ciss_df, env_df, "flat", "earth_50uT", "none")["total_cum90"]
            dinuc_s2a.append(100.0 * (s2_d - s0_d) / s0_d)
            if g4_free_fake_seq is None and not np.any(gm_dn):
                g4_free_fake_seq = f_dn
                g4_free_fake_res = r_dn

            f_mn = m5.mononucleotide_shuffle(seq, rng)
            r_mn = m5.solve_gksl_hole_transport(f_mn, band_width=5)
            gm_mn = r_mn["g4_mask"]
            mono_g4.append(float(np.sum(r_mn["P_trap"][gm_mn])) if np.any(gm_mn) else 0.0)

        if g4_free_fake_seq is None:
            for _ in range(50):
                cand = m5.strand_balanced_gc_fake(seq, rng)
                rc = m5.solve_gksl_hole_transport(cand, band_width=5)
                if not np.any(rc["g4_mask"]):
                    g4_free_fake_seq = cand
                    g4_free_fake_res = rc
                    break

        p_gc_g4 = (1 + sum(x >= real_g4_share for x in gc_bal_g4)) / (N_SHUF + 1)
        p_gc_s2a = (1 + sum(x >= real_s2a_pct for x in gc_bal_s2a)) / (N_SHUF + 1)
        p_dn_g4 = (1 + sum(x >= real_g4_share for x in dinuc_g4)) / (N_SHUF + 1)
        p_dn_s2a = (1 + sum(x >= real_s2a_pct for x in dinuc_s2a)) / (N_SHUF + 1)
        p_mn_g4 = (1 + sum(x >= real_g4_share for x in mono_g4)) / (N_SHUF + 1)

        rvf_rows.append({
            "locus_id": lid,
            "label": item["label"],
            "coord": item["coord"],
            "rel_tss": item["rel_tss"],
            "gc_pct": 100.0 * (seq.count("G") + seq.count("C")) / 60.0,
            "real_g4_sites": real_g4_sites,
            "real_g4_trap_share_pct": 100.0 * real_g4_share,
            "uncoupled_g4_share_pct": 100.0 * unc_g4_share,
            "gc_bal_fake_g4_mean_pct": 100.0 * float(np.mean(gc_bal_g4)),
            "perm_p_gc_bal_g4": p_gc_g4,
            "dinuc_fake_g4_mean_pct": 100.0 * float(np.mean(dinuc_g4)),
            "perm_p_dinuc_g4": p_dn_g4,
            "mono_fake_g4_mean_pct": 100.0 * float(np.mean(mono_g4)),
            "perm_p_mono_g4": p_mn_g4,
            "real_S2a_50uT_CISS_pct": real_s2a_pct,
            "gc_bal_S2a_mean_pct": float(np.mean(gc_bal_s2a)),
            "perm_p_gc_bal_S2a": p_gc_s2a,
            "dinuc_S2a_mean_pct": float(np.mean(dinuc_s2a)),
            "perm_p_dinuc_S2a": p_dn_s2a,
            "real_gini": real_gini,
            "real_top5_pct": 100.0 * real_top5,
            "real_peak_pct": 100.0 * real_peak,
            "real_S0_cum90": s0_real,
            "real_S6_cum90": s6_real,
            "real_S6_rel_pct": 100.0 * (s6_real - s0_real) / s0_real,
            "real_sequence": seq,
        })

        ablation_rows.extend(run_ablation_suite(seq, res_real, ms, ciss_df, env_df, lid, item["label"]))
        if lid in ("CRY1_L1_ProxProm_G4", "CRY1_L2_DistalProm_SuperG4") and g4_free_fake_seq is not None:
            ablation_rows.extend(
                run_ablation_suite(g4_free_fake_seq, g4_free_fake_res, ms, ciss_df, env_df, f"{lid}_G4FreeFake", f"{item['label']} (G4-Free Fake)")
            )

    rvf_df = pd.DataFrame(rvf_rows)
    abl_df = pd.DataFrame(ablation_rows)
    rvf_df.to_csv(OUT_DIR / "cry1_real_vs_fake_circuits.csv", index=False)
    abl_df.to_csv(OUT_DIR / "cry1_external_signal_ablation_S0_S7.csv", index=False)

    print("\n=== REAL VS FAKE HUMAN CRY1 CIRCUITS ===")
    cols_show = [
        "locus_id", "gc_pct", "real_g4_sites", "real_g4_trap_share_pct",
        "gc_bal_fake_g4_mean_pct", "perm_p_gc_bal_g4", "dinuc_fake_g4_mean_pct",
        "perm_p_dinuc_g4", "real_S2a_50uT_CISS_pct", "real_S6_rel_pct", "real_gini"
    ]
    print(rvf_df[cols_show].to_string(index=False))

    # 5. Non-Local 5-30 bp Single-Site Circuit-Breaker Perturbation
    cb_rows = []
    cb_summary = {}
    for target_lid in ["CRY1_L1_ProxProm_G4", "CRY1_L2_DistalProm_SuperG4"]:
        seq_wt = [x["seq"] for x in loci_data if x["locus_id"] == target_lid][0]
        res_wt_u = gksl_cache[target_lid]
        g4_idx = np.where(res_wt_u["g4_mask"])[0]
        mid_g4 = [i for i in g4_idx if 15 <= i <= 45]
        x0 = int(mid_g4[int(np.argmax(res_wt_u["P_trap"][mid_g4]))]) if mid_g4 else int(np.argmax(res_wt_u["P_trap"]))
        wt_b = seq_wt[x0]
        mut_b = "T" if wt_b == "G" else "A"
        mut_label = f"{wt_b}{x0+1}{mut_b}"
        seq_mut = seq_wt[:x0] + mut_b + seq_wt[x0 + 1 :]

        inj_x = max(2, x0 - 10)
        rho_loc = np.zeros(60)
        rho_loc[inj_x] = 1.0
        for mode_name, rho0 in [("Uniform_WholeLocus", None), (f"Localized_Upstream_x{inj_x+1}", rho_loc)]:
            r_wt = m5.solve_gksl_hole_transport(seq_wt, rho0_diag=rho0, band_width=5)
            r_sub = m5.solve_gksl_hole_transport(seq_mut, rho0_diag=rho0, band_width=5)
            r_mm = m5.solve_gksl_hole_transport(seq_wt, rho0_diag=rho0, mismatch_pos=x0, band_width=5)
            r_u_wt = m5.solve_gksl_hole_transport(seq_wt, rho0_diag=rho0, uncoupled_null=True, band_width=0)
            r_u_sub = m5.solve_gksl_hole_transport(seq_mut, rho0_diag=rho0, uncoupled_null=True, band_width=0)

            s6_wt = m5.compute_sequence_mutation_profile(seq_wt, r_wt, ms, ciss_df, env_df, "aged_0_90", "earth_50uT", "Sea_Level_0m")["site_cum90"]
            s6_sub = m5.compute_sequence_mutation_profile(seq_mut, r_sub, ms, ciss_df, env_df, "aged_0_90", "earth_50uT", "Sea_Level_0m")["site_cum90"]
            s7_wt = m5.compute_sequence_mutation_profile(seq_wt, r_wt, ms, ciss_df, env_df, "antiphase", "hmf_0p5uT", "Mars_1000d_GCR")["site_cum90"]
            s7_sub = m5.compute_sequence_mutation_profile(seq_mut, r_sub, ms, ciss_df, env_df, "antiphase", "hmf_0p5uT", "Mars_1000d_GCR")["site_cum90"]

            for i in range(60):
                dist = i - x0
                in_dist = 5 <= abs(dist) <= 30
                rel_sub = 100.0 * (r_sub["P_trap"][i] - r_wt["P_trap"][i]) / max(1e-18, r_wt["P_trap"][i])
                rel_mm = 100.0 * (r_mm["P_trap"][i] - r_wt["P_trap"][i]) / max(1e-18, r_wt["P_trap"][i])
                rel_unc = 100.0 * (r_u_sub["P_trap"][i] - r_u_wt["P_trap"][i]) / max(1e-18, r_u_wt["P_trap"][i])
                rel_s6 = 100.0 * (s6_sub[i] - s6_wt[i]) / max(1e-18, s6_wt[i])
                rel_s7 = 100.0 * (s7_sub[i] - s7_wt[i]) / max(1e-18, s7_wt[i])
                cb_rows.append({
                    "locus_id": target_lid,
                    "mutation": mut_label,
                    "x0_1idx": x0 + 1,
                    "g4_sites_wt": int(np.sum(r_wt["g4_mask"])),
                    "g4_sites_mut": int(np.sum(r_sub["g4_mask"])),
                    "injection_mode": mode_name,
                    "site_1idx": i + 1,
                    "wt_base": seq_wt[i],
                    "dist_bp": dist,
                    "in_distal_5_30bp": in_dist,
                    "P_trap_WT": float(r_wt["P_trap"][i]),
                    "P_trap_Sub": float(r_sub["P_trap"][i]),
                    "P_trap_Mismatch": float(r_mm["P_trap"][i]),
                    "rel_delta_Sub_pct": float(rel_sub),
                    "rel_delta_Mismatch_pct": float(rel_mm),
                    "rel_delta_Uncoupled_pct": float(rel_unc),
                    "S6_Earth_site_rel_shift_pct": float(rel_s6),
                    "S7_Mars_site_rel_shift_pct": float(rel_s7),
                })

        sub_df = pd.DataFrame([r for r in cb_rows if r["locus_id"] == target_lid])
        cb_summary[target_lid] = {}
        print(f"\n=== CIRCUIT-BREAKER REWIRING: {target_lid} ({mut_label}, WT G4={int(np.sum(res_wt_u['g4_mask']))} -> Mut G4={int(np.sum(m5.find_g4_mask(seq_mut)))}) ===")
        for mname in sub_df["injection_mode"].unique():
            d = sub_df[(sub_df["injection_mode"] == mname) & (sub_df["in_distal_5_30bp"]) & (sub_df["P_trap_WT"] > 1e-3)]
            if len(d) == 0:
                d = sub_df[(sub_df["injection_mode"] == mname) & (sub_df["in_distal_5_30bp"])]
            top_sub = d.loc[d["rel_delta_Sub_pct"].abs().idxmax()]
            top_mm = d.loc[d["rel_delta_Mismatch_pct"].abs().idxmax()]
            max_unc = float(d["rel_delta_Uncoupled_pct"].abs().max())
            print(
                f"  {mname:26s}: max distal Sub shift = {top_sub['rel_delta_Sub_pct']:+7.2f}% at site {int(top_sub['site_1idx'])} "
                f"({int(top_sub['dist_bp']):+d} bp; S6={top_sub['S6_Earth_site_rel_shift_pct']:+6.2f}%, S7={top_sub['S7_Mars_site_rel_shift_pct']:+6.2f}%)"
                f" | max Mismatch = {top_mm['rel_delta_Mismatch_pct']:+6.2f}% at site {int(top_mm['site_1idx'])} ({int(top_mm['dist_bp']):+d} bp)"
                f" | Uncoupled null = {max_unc:.6f}%"
            )
            cb_summary[target_lid][mname] = {
                "mutation": mut_label,
                "wt_g4_sites": int(np.sum(res_wt_u["g4_mask"])),
                "mut_g4_sites": int(np.sum(m5.find_g4_mask(seq_mut))),
                "max_distal_sub_pct": float(top_sub["rel_delta_Sub_pct"]),
                "max_distal_sub_site": int(top_sub["site_1idx"]),
                "max_distal_sub_dist_bp": int(top_sub["dist_bp"]),
                "max_distal_s6_pct": float(top_sub["S6_Earth_site_rel_shift_pct"]),
                "max_distal_s7_pct": float(top_sub["S7_Mars_site_rel_shift_pct"]),
                "max_distal_mm_pct": float(top_mm["rel_delta_Mismatch_pct"]),
                "uncoupled_null_pct": max_unc,
            }

    cb_df = pd.DataFrame(cb_rows)
    cb_df.to_csv(OUT_DIR / "cry1_circuit_breaker_rewiring.csv", index=False)

    print("\n=== EXTERNAL-SIGNAL ABLATION (S0-S7): CRY1 Proximal Promoter G4 vs G4-Free Fake ===")
    p1 = abl_df[abl_df["target_id"] == "CRY1_L1_ProxProm_G4"].set_index("condition_id")
    p1f = abl_df[abl_df["target_id"] == "CRY1_L1_ProxProm_G4_G4FreeFake"].set_index("condition_id")
    p2 = abl_df[abl_df["target_id"] == "CRY1_L2_DistalProm_SuperG4"].set_index("condition_id")
    p4 = abl_df[abl_df["target_id"] == "CRY1_L4_Intron1_G4"].set_index("condition_id")
    p5 = abl_df[abl_df["target_id"] == "CRY1_L5_Exon7_FAD_Coding"].set_index("condition_id")
    comp = pd.DataFrame({
        "Condition": p1["condition_label"],
        "L1_ProxG4_pct": p1["rel_shift_vs_S0_pct"],
        "L1_Fake_pct": p1f["rel_shift_vs_S0_pct"],
        "L2_SuperG4_pct": p2["rel_shift_vs_S0_pct"],
        "L4_Int1G4_pct": p4["rel_shift_vs_S0_pct"],
        "L5_Exon7_pct": p5["rel_shift_vs_S0_pct"],
    })
    print(comp.to_string())

    summary = {
        "gene": "CRY1 (Homo sapiens, Entrez 1407, ENSG00000008405, UniProt Q16526)",
        "refseq_genomic": "NC_000012.12:106991364-107093857 (-)",
        "refseq_mrna": "NM_004075.5",
        "refseq_protein": "NP_004066.1 (586 aa, Clade B mammalian cryptochrome)",
        "gksl_max_prob_sum_err": max_prob_err,
        "gksl_min_eig_norm": min_eig_all,
        "gene_90yr_polb_per_1M": gene_90yr_1M,
        "gene_90yr_oqs_per_1M": gene_oqs_90yr_1M,
        "cds_90yr_polb_per_1M": cds_90yr_1M,
        "cds_90yr_oqs_per_1M": cds_oqs_90yr_1M,
        "circuit_breaker": cb_summary,
    }
    (OUT_DIR / "cry1_summary.json").write_text(json.dumps(summary, indent=2))

    # 6. Generate Clean Publication-Grade 3-Panel Figure (PNG + SVG)
    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
        "xtick.labelsize": 7.6, "ytick.labelsize": 7.6, "legend.fontsize": 7.2,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.7), dpi=300)

    ax = axes[0]
    show_cids = [
        "S1a_Circadian_Aligned_Only", "S1c_Circadian_Aged90_Only",
        "S2a_Geomagnetic_50uT_Only", "S2b_Geomagnetic_PolarityFlip",
        "S3_Quiet_Sq_50nT_Null", "S4b_Cosmic_SeaLevel_Only",
        "S4c_Cosmic_HighAlt_Only", "S5_Excluded_Neutrino_SRGR",
        "S6_Full_Earth_SeaLevel", "S7a_Full_Space_ISS_LEO", "S7b_Full_Space_Mars_GCR",
    ]
    short_lbl = [
        "S1a: Circadian Aligned", "S1c: Circadian 0–90 yr",
        "S2a: Geomag +50 µT CISS", "S2b: Geomag −50 µT Flip",
        "S3: Quiet 50 nT Sq (Null)", "S4b: Cosmic Sea Level",
        "S4c: Cosmic 4.5 km Alt", "S5: Neutrino+SR/GR (Null)",
        "S6: Full Earth (Sea)", "S7a: Full ISS LEO", "S7b: Full Mars GCR",
    ]
    y = np.arange(len(show_cids))
    v_l1 = [p1.loc[c, "rel_shift_vs_S0_pct"] for c in show_cids]
    v_l2 = [p2.loc[c, "rel_shift_vs_S0_pct"] for c in show_cids]
    v_fk = [p1f.loc[c, "rel_shift_vs_S0_pct"] for c in show_cids]
    g4_l1_n = int(rvf_df.loc[rvf_df["locus_id"] == "CRY1_L1_ProxProm_G4", "real_g4_sites"].iloc[0])
    g4_l2_n = int(rvf_df.loc[rvf_df["locus_id"] == "CRY1_L2_DistalProm_SuperG4", "real_g4_sites"].iloc[0])
    h = 0.27
    ax.barh(y + h, v_l2, height=h, color="#7b2cbf", label=f"CRY1 Distal Super-G4 ({g4_l2_n} G4 bp)")
    ax.barh(y, v_l1, height=h, color="#1d4ed8", label=f"CRY1 Proximal Prom G4 ({g4_l1_n} G4 bp)")
    ax.barh(y - h, v_fk, height=h, color="#94a3b8", hatch="///", edgecolor="#475569", linewidth=0.4, label="G4-Free Matched Fake (0 G4 bp)")
    ax.axvline(0.0, color="#0f172a", lw=0.8)
    ax.set_xscale("symlog", linthresh=10.0)
    ax.set_xlim(-15, 450)
    ax.set_yticks(y)
    ax.set_yticklabels(short_lbl)
    ax.invert_yaxis()
    ax.set_xlabel("90-yr Mutation Shift vs. S0 All External OFF (%, symlog)")
    ax.set_title("A. Human CRY1 External-Signal Ablation")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=1, frameon=True, framealpha=0.95, fontsize=7.2)
    ax.grid(axis="x", ls=":", alpha=0.45)

    ax = axes[1]
    l_short = ["L1 Prox\nProm G4", "L2 Distal\nSuper-G4", "L3 Prom\nE-box", "L4 Intron1\nG4", "L5 Exon7\nFAD CDS", "L6 Intron1\nAT Ctrl"]
    x = np.arange(len(l_short))
    w = 0.34
    real_g4_v = rvf_df["real_g4_trap_share_pct"].values
    fake_g4_v = rvf_df["gc_bal_fake_g4_mean_pct"].values
    ciss_v = rvf_df["real_S2a_50uT_CISS_pct"].values
    ax.bar(x - w / 2, real_g4_v, width=w, color="#1d4ed8", label="Real CRY1 G4 Trap Share (%)")
    ax.bar(x + w / 2, fake_g4_v, width=w, color="#cbd5e1", edgecolor="#475569", lw=0.6, label="GC-Balanced Duplex Fake (%)")
    for xi, (rv, cv, pv) in enumerate(zip(real_g4_v, ciss_v, rvf_df["perm_p_gc_bal_g4"].values)):
        if rv > 1.0:
            x_txt = xi - w / 2 + (0.08 if xi == 0 else 0.0)
            ax.text(x_txt, rv + 2.2, f"{rv:.1f}%\n(+{cv:.1f}% CISS)\np={pv:.4f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#1e3a8a")
        else:
            ax.text(xi, 2.2, "0% G4\n(0% CISS)", ha="center", va="bottom", fontsize=6.4, color="#64748b")
    ax.set_xlim(-0.82, 5.65)
    ax.set_ylim(0, 126)
    ax.set_xticks(x)
    ax.set_xticklabels(l_short, fontsize=7.2)
    ax.set_ylabel("Oxidative Hole Trapping Inside G4 (%)")
    ax.set_title("B. Six Native Human CRY1 Loci vs. Fakes")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=True, framealpha=0.95, fontsize=7.2)
    ax.grid(axis="y", ls=":", alpha=0.45)

    ax = axes[2]
    d1_u = cb_df[(cb_df["locus_id"] == "CRY1_L1_ProxProm_G4") & (cb_df["injection_mode"] == "Uniform_WholeLocus")]
    d1_l = cb_df[(cb_df["locus_id"] == "CRY1_L1_ProxProm_G4") & (cb_df["injection_mode"].str.startswith("Localized"))]
    d2_u = cb_df[(cb_df["locus_id"] == "CRY1_L2_DistalProm_SuperG4") & (cb_df["injection_mode"] == "Uniform_WholeLocus")]
    d2_l = cb_df[(cb_df["locus_id"] == "CRY1_L2_DistalProm_SuperG4") & (cb_df["injection_mode"].str.startswith("Localized"))]
    m1_u = d1_u[(d1_u["P_trap_WT"] > 1e-3) | (d1_u["dist_bp"] == 0)]
    m1_l = d1_l[(d1_l["P_trap_WT"] > 1e-3) | (d1_l["dist_bp"] == 0)]
    m2_u = d2_u[(d2_u["P_trap_WT"] > 1e-3) | (d2_u["dist_bp"] == 0)]
    m2_l = d2_l[(d2_l["P_trap_WT"] > 1e-3) | (d2_l["dist_bp"] == 0)]
    ax.axvspan(-30, -5, color="#e0f2fe", alpha=0.45, label="Distal 5–30 bp window")
    ax.axvspan(5, 30, color="#e0f2fe", alpha=0.45)
    ax.axhline(0.0, color="#dc2626", ls="--", lw=1.0, label="Uncoupled null (t=0): 0.00%")
    ax.plot(m1_u["dist_bp"], m1_u["rel_delta_Sub_pct"], "o-", ms=3.2, lw=1.1, color="#1d4ed8", label=f"L1 ProxG4 ({m1_u['mutation'].iloc[0]}, unif., 17→0 G4)")
    ax.plot(m1_l["dist_bp"], m1_l["rel_delta_Sub_pct"], "s-", ms=2.6, lw=0.9, color="#0284c7", alpha=0.85, label=f"L1 ProxG4 ({m1_l['mutation'].iloc[0]}, local, 17→0 G4)")
    ax.plot(m2_u["dist_bp"], m2_u["rel_delta_Sub_pct"], "^-", ms=2.8, lw=0.95, color="#7b2cbf", alpha=0.85, label=f"L2 SuperG4 ({m2_u['mutation'].iloc[0]}, unif., 42→41 G4)")
    ax.plot(m2_l["dist_bp"], m2_l["rel_delta_Sub_pct"], "v--", ms=2.6, lw=0.9, color="#c026d3", alpha=0.85, label=f"L2 SuperG4 ({m2_l['mutation'].iloc[0]}, local, 42→41 G4)")
    ax.set_xlim(-32, 32)
    ax.set_ylim(-108, 106)
    ax.set_xlabel("Distance from Single-Site Circuit-Breaker Break (bp)")
    ax.set_ylabel("Distal Site Trapping Shift ΔP/P (%)")
    ax.set_title("C. Non-Local 5–30 bp Rewiring in CRY1")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, framealpha=0.95, fontsize=6.4, columnspacing=0.9)
    ax.grid(ls=":", alpha=0.45)

    fig.suptitle("Human CRY1 Open-Quantum DNA Circuit Audit (NC_000012.12)", fontsize=11, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.12, right=0.985, top=0.88, bottom=0.28, wspace=0.28)
    for out_path in (
        OUT_DIR / "fig_cry1_human_circuit_ablation.png",
        ASSETS_DIR / "figS2_cry1_human_circuit_ablation.png",
    ):
        fig.savefig(out_path, dpi=300)
    for out_path in (
        OUT_DIR / "fig_cry1_human_circuit_ablation.svg",
        ASSETS_DIR / "figS2_cry1_human_circuit_ablation.svg",
    ):
        fig.savefig(out_path)
    plt.close(fig)
    print(f"\nSaved figure pair and CSVs under {OUT_DIR} and {ASSETS_DIR} | max_prob_err={max_prob_err:.2e}, min_eig={min_eig_all:.4f}")


if __name__ == "__main__":
    main()
