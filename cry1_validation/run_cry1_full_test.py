#!/usr/bin/env python3
"""
Human CRY1 (Cryptochrome Circadian Regulator 1; GRCh38 NC_000012.12, minus strand)
v3.0.0 Application of the Strand-Symmetric Glauber KMS Davies-GKSL DNA Circuit Framework:
  - Tier 1-3 CRY1 Gene-Scale & CDS Odometer Budget (explicit single-copy allele & diploid 2-copy)
  - Exact eigenbasis Glauber Davies-GKSL (Eq. S4) pi-Stack DNA Circuits across 6 native 60 bp CRY1 loci
    (with no-G4-bonus and RateNorm ablations; exact strand-symmetric G4 sequence mask)
  - Real vs. Fake Controls (unfiltered N=200 strand-balanced GC-matched duplex,
    Eulerian dinuc, mononuc, and exact uncoupled null t_nn=0)
  - 20-Subcondition External-Signal Include/Exclude Ablation (S0-S7d, including
    3D isotropic chromatin null, 40 uT ISS LEO, and 1,000-d Mars / 1-yr ISS whole-life)
  - Non-Local 5-30 bp Single-Site Circuit-Breaker & Mismatch Rewiring (NaN for undefined
    localized-injection ratios + explicit absolute deltas)
  - Publication-Grade 3-Panel Supplementary Figure S2 (PNG + SVG)

Imports the exact certified v3.0.0 Glauber Eq. S4 solver from scripts/run_dna_circuit_and_ltee_module5.py
with ZERO parameter changes (SEED = 20261225).
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = Path(os.environ.get("POLB_OUT_DIR", str(REPO_ROOT))).resolve()
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import run_dna_circuit_and_ltee_module5 as m5

OUT_DIR = OUT_ROOT / "cry1_validation"
ASSETS_DIR = (OUT_ROOT / "figures") if ((OUT_ROOT / "figures").exists() and not (OUT_ROOT / "assets").exists()) else (OUT_ROOT / "assets")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
INPUTS_CRY1 = REPO_ROOT / "inputs" / "cry1"

SEED = 20261225
N_SHUF = 200
SEQ_STOP = 107098549   # 1-based chr12 coordinate of index 0 in sense FASTA
SEQ_START = 106990364
TSS_IDX = 5000         # Verified exact match to NM_004075.5 5' end (chr12:107093549)


def load_cry1_sense_seq() -> str:
    txt = (INPUTS_CRY1 / "CRY1_GRCh38_NC_000012_12_sense.fasta").read_text(encoding="utf-8")
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip() and not ln.startswith(">")]
    return "".join(lines).upper()


def idx_to_chr12(start_idx: int, end_idx_excl: int) -> str:
    c_hi = SEQ_STOP - start_idx
    c_lo = SEQ_STOP - (end_idx_excl - 1)
    return f"NC_000012.12:{c_lo}-{c_hi} (-)"


def extract_60bp_centered(seq: str, center_idx: int) -> tuple[str, int, int]:
    s = max(0, center_idx - 30)
    e = s + 60
    return seq[s:e], s, e


def run_ablation_suite(
    seq: str,
    gksl_res: dict,
    ms: dict,
    ciss_df: pd.DataFrame,
    env_df: pd.DataFrame,
    target_id: str,
    target_label: str,
) -> list[dict]:
    """Run exact 20-subcondition S0-S7d external-signal include/exclude ablation matrix."""
    conditions = [
        ("S0_All_External_OFF", "All External OFF (Tier 1 Isolated)", "flat", "off", "none", False, 90.0),
        ("S1a_Circadian_Aligned_Only", "+ Circadian 24h Aligned ONLY", "aligned", "off", "none", False, 90.0),
        ("S1b_Circadian_Antiphase_Only", "+ Circadian Antiphase ONLY", "antiphase", "off", "none", False, 90.0),
        ("S1c_Circadian_Aged90_Only", "+ Circadian 0-90yr Drift ONLY", "aged_0_90", "off", "none", False, 90.0),
        ("S2a_Geomagnetic_50uT_Oriented", "+ Geomagnetic +50 uT Oriented 75deg ONLY", "flat", "earth_50uT", "none", False, 90.0),
        ("S2b_Geomagnetic_PolarityFlip", "+ Geomagnetic -50 uT Oriented Flip ONLY", "flat", "polarity_minus50uT", "none", False, 90.0),
        ("S2c_Hypomagnetic_0p5uT_Only", "+ Hypomagnetic 0.5 uT Shield ONLY", "flat", "hmf_0p5uT", "none", False, 90.0),
        ("S2d_Geomagnetic_50uT_Isotropic", "+ Geomagnetic 50 uT 3D Isotropic ONLY", "flat", "isotropic_50uT", "none", False, 90.0),
        ("S3_Quiet_Sq_50nT_Null", "+ Quiet 50 nT Sq Ripple ONLY (Null)", "flat", "sq_50nT", "none", False, 90.0),
        ("S4a_Cosmic_DeepSea_Only", "+ Cosmic Deep Sea 4,000m ONLY", "flat", "off", "Deep_Sea_4000m", False, 90.0),
        ("S4b_Cosmic_SeaLevel_Only", "+ Cosmic Sea Level 0m ONLY", "flat", "off", "Sea_Level_0m", False, 90.0),
        ("S4c_Cosmic_HighAlt_Only", "+ Cosmic High Alt 4,500m ONLY", "flat", "off", "High_Altitude_4500m", False, 90.0),
        ("S4d_Cosmic_ISS_LEO_AnnualRate", "+ Cosmic ISS LEO 408km (90-yr Annualized)", "flat", "off", "ISS_LEO_400km", False, 90.0),
        ("S4e_Cosmic_Mars_GCR_AnnualRate", "+ Cosmic Mars MSL/RAD (90-yr Annualized)", "flat", "off", "Mars_1000d_GCR", False, 90.0),
        ("S5_Excluded_Neutrino_SRGR", "+ Solar Neutrino + SR/GR ONLY (Null)", "flat", "off", "none", True, 90.0),
        ("S6_Full_Earth_SeaLevel", "FULL EARTH (Aged Circ + 50 uT + Sea Cosmic)", "aged_0_90", "earth_50uT", "Sea_Level_0m", False, 90.0),
        ("S7a_Full_ISS_LEO_AnnualRate", "FULL ISS LEO (Desync + 40 uT + LEO; Annualized)", "antiphase", "iss_40uT", "ISS_LEO_400km", False, 90.0),
        ("S7b_Full_Mars_GCR_AnnualRate", "FULL MARS GCR (Desync + 0.5 uT + RAD; Annualized)", "antiphase", "hmf_0p5uT", "Mars_1000d_GCR", False, 90.0),
        ("S7c_Mars_1000d_WholeLife", "MARS 1,000-d MISSION + 87.26-yr S0 Whole-Life", "antiphase", "hmf_0p5uT", "Mars_1000d_GCR", False, 1000.0 / 365.25),
        ("S7d_ISS_1yr_WholeLife", "ISS 1-yr MISSION + 89-yr S0 Whole-Life", "antiphase", "iss_40uT", "ISS_LEO_400km", False, 1.0),
    ]
    rows = []
    s0_out = m5.compute_sequence_mutation_profile(
        seq, gksl_res, ms, ciss_df, env_df,
        circadian_mode="flat", magnetic_mode="off", cosmic_env="none",
        include_excluded_nulls=False, years=90.0, cohort_cells=1.0e6,
    )
    s0_val = float(s0_out["total_cum90"])
    s0_site = s0_out["site_cum90"]

    for cid, clbl, cmode, mmode, cenv, nulls, dur_yr in conditions:
        if dur_yr < 90.0:
            rem_yr = 90.0 - dur_yr
            out_m = m5.compute_sequence_mutation_profile(
                seq, gksl_res, ms, ciss_df, env_df,
                circadian_mode=cmode, magnetic_mode=mmode, cosmic_env=cenv,
                include_excluded_nulls=nulls, years=dur_yr, cohort_cells=1.0e6,
            )
            site_c = out_m["site_cum90"] + s0_site * (rem_yr / 90.0)
            cum90 = float(np.sum(site_c))
            bits_yr = float((cum90 / 90.0) * np.log2(3.0))
        else:
            out = m5.compute_sequence_mutation_profile(
                seq, gksl_res, ms, ciss_df, env_df,
                circadian_mode=cmode, magnetic_mode=mmode, cosmic_env=cenv,
                include_excluded_nulls=nulls, years=90.0, cohort_cells=1.0e6,
            )
            cum90 = float(out["total_cum90"])
            site_c = out["site_cum90"]
            bits_yr = float(out["bits_per_cohort_yr"])

        rel_pct = 100.0 * (cum90 - s0_val) / s0_val
        peak_i = int(np.argmax(site_c))
        rows.append({
            "target_id": target_id,
            "target_label": target_label,
            "condition_id": cid,
            "condition_label": clbl,
            "exposure_years": float(dur_yr),
            "g4_sites": int(np.sum(gksl_res["g4_mask"])),
            "cum90_muts_per1M_cells": cum90,
            "delta_vs_S0_per1M": cum90 - s0_val,
            "rel_shift_vs_S0_pct": rel_pct,
            "bits_per_1M_cells_yr": bits_yr,
            "hotspot_gini": m5.gini_coefficient(site_c),
            "peak_site_1idx": peak_i + 1,
            "peak_site_share_pct": 100.0 * float(site_c[peak_i] / np.sum(site_c)),
        })
    return rows


def main() -> None:
    rng = np.random.default_rng(SEED)
    seq_full = load_cry1_sense_seq()
    ms, ciss_df, env_df, _ = m5.load_certified_tier123_params()
    with open(INPUTS_CRY1 / "NP_004066_1.json", "r", encoding="utf-8") as fh:
        prot_rec = json.load(fh)[0]
    prot_seq = prot_rec["sequence"].upper()

    # 1. Inspect CRY1 protein Trp positions (human Clade B cryptochrome; note: W count != photochemistry)
    trp_positions = [i + 1 for i, aa in enumerate(prot_seq) if aa == "W"]
    print(f"=== HUMAN CRY1 PROTEIN AUDIT (NP_004066.1, {len(prot_seq)} aa) ===")
    print(f"Total Trp (W) residues: {len(trp_positions)}; positions: {trp_positions}")

    # 2. Identify the 6 authentic 60 bp human CRY1 loci directly from NC_000012.12
    pat_g = re.compile(r"G{3,}[ACGT]{1,7}G{3,}[ACGT]{1,7}G{3,}[ACGT]{1,7}G{3,}")
    pat_c = re.compile(r"C{3,}[ACGT]{1,7}C{3,}[ACGT]{1,7}C{3,}[ACGT]{1,7}C{3,}")
    intron1_g4s = []
    for st, pat in [("+", pat_g), ("-", pat_c)]:
        for m in pat.finditer(seq_full, 5746, 76357):
            intron1_g4s.append((m.start(), m.end(), st, m.group(0)))
    intron1_g4s.sort()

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

    print("\n=== AUTHENTIC 60 bp HUMAN CRY1 LOCI (STRAND-SYMMETRIC G4 MASK) ===")
    loci_data = []
    for lid, lbl, ctr in loci_specs:
        s60, s_i, e_i = extract_60bp_centered(seq_full, ctr)
        coord = idx_to_chr12(s_i, e_i)
        rel_lo, rel_hi = s_i - TSS_IDX, e_i - TSS_IDX - 1
        gc = 100.0 * (s60.count("G") + s60.count("C")) / 60.0
        g4_n = int(np.sum(m5.find_g4_mask(s60)))
        print(f"{lid:28s} | {coord:30s} | relTSS {rel_lo:+7d}..{rel_hi:+7d} | GC={gc:4.1f}% | G4={g4_n:2d}")
        loci_data.append({
            "locus_id": lid,
            "label": lbl,
            "coord": coord,
            "rel_tss": f"{rel_lo:+d}..{rel_hi:+d}",
            "seq": s60,
        })

    # 3. Tier 1-3 Gene-Scale & CDS Odometer Budget (Explicit Single-Copy Allele & Diploid 2-Copy)
    gene_len_bp = 107093857 - 106991364 + 1  # 102,494 bp
    cds_len_bp = len(prot_seq) * 3 + 3       # 1,761 bp
    r0_per_bp_yr = ms["polb_ref_sSNVs_yr_total"] / 6.0e9
    r0_oqs_per_bp_yr = ms["polb_ref_sSNVs_yr_OQS_taut"] / 6.0e9
    gene_90yr_1M_haploid = r0_per_bp_yr * gene_len_bp * 90.0 * 1.0e6
    gene_oqs_90yr_1M_haploid = r0_oqs_per_bp_yr * gene_len_bp * 90.0 * 1.0e6
    cds_90yr_1M_haploid = r0_per_bp_yr * cds_len_bp * 90.0 * 1.0e6
    cds_oqs_90yr_1M_haploid = r0_oqs_per_bp_yr * cds_len_bp * 90.0 * 1.0e6
    print("\n=== TIER 1-3 HUMAN CRY1 GENE-SCALE ODOMETER (90 yr, 10^6 neurons) ===")
    print(f"Single-copy allele (1x reference length, {gene_len_bp:,} bp): "
          f"{gene_90yr_1M_haploid:,.1f} POLB sSNVs ({gene_oqs_90yr_1M_haploid:,.1f} tautomer) | "
          f"Diploid (2 alleles): {2*gene_90yr_1M_haploid:,.1f} POLB sSNVs")
    print(f"Single-copy CDS ({cds_len_bp:,} bp): "
          f"{cds_90yr_1M_haploid:,.1f} POLB sSNVs ({cds_oqs_90yr_1M_haploid:,.1f} tautomer) | "
          f"Diploid (2 alleles): {2*cds_90yr_1M_haploid:,.1f} POLB sSNVs")

    # 4. Run Exact Eigenbasis Davies-GKSL + No-G4-Bonus + RateNorm + Real-vs-Fake Controls
    rvf_rows = []
    ablation_rows = []
    gksl_cache = {}
    max_prob_err = 0.0
    max_rc_err = 0.0
    min_eig_all = 1.0

    for item in loci_data:
        lid = item["locus_id"]
        seq = item["seq"]
        res_real = m5.solve_gksl_hole_transport(seq, check_psd=True)
        res_rc = m5.solve_gksl_hole_transport(m5.revcomp(seq))
        rc_err = float(np.max(np.abs(res_real["P_trap"] - res_rc["P_trap"][::-1])))
        res_nobonus = m5.solve_gksl_hole_transport(seq, g4_bonus=False)
        res_rn = m5.solve_rate_norm_null(seq)
        res_unc = m5.solve_gksl_hole_transport(seq, uncoupled_null=True)

        gksl_cache[lid] = res_real
        max_prob_err = max(max_prob_err, res_real["prob_sum_err"])
        max_rc_err = max(max_rc_err, rc_err)
        min_eig_all = min(min_eig_all, res_real["min_eig_norm"])

        g4_mask = res_real["g4_mask"]
        real_g4_sites = int(np.sum(g4_mask))
        real_g4_share = float(np.sum(res_real["P_trap"][g4_mask])) if real_g4_sites > 0 else 0.0
        nobonus_g4_share = float(np.sum(res_nobonus["P_trap"][g4_mask])) if real_g4_sites > 0 else 0.0
        rn_g4_share = float(np.sum(res_rn["P_trap"][g4_mask])) if real_g4_sites > 0 else 0.0
        unc_g4_share = float(np.sum(res_unc["P_trap"][g4_mask])) if real_g4_sites > 0 else 0.0
        real_gini = m5.gini_coefficient(res_real["P_trap"])
        real_top5 = float(np.sum(np.sort(res_real["P_trap"])[-5:]))
        real_peak = float(np.max(res_real["P_trap"]))

        s0_real = m5.compute_sequence_mutation_profile(seq, res_real, ms, ciss_df, env_df, "flat", "off", "none")["total_cum90"]
        s2a_real = m5.compute_sequence_mutation_profile(seq, res_real, ms, ciss_df, env_df, "flat", "earth_50uT", "none")["total_cum90"]
        s6_real = m5.compute_sequence_mutation_profile(seq, res_real, ms, ciss_df, env_df, "aged_0_90", "earth_50uT", "Sea_Level_0m")["total_cum90"]
        real_s2a_pct = 100.0 * (s2a_real - s0_real) / s0_real

        gc_bal_g4, gc_bal_s2a = [], []
        dinuc_g4, dinuc_s2a = [], []
        mono_g4 = []
        dinuc_zero_g4 = 0
        g4_free_fake_seq = None
        g4_free_fake_res = None

        for _ in range(N_SHUF):
            f_gc = m5.strand_balanced_gc_fake(seq, rng)
            r_gc = m5.solve_gksl_hole_transport(f_gc)
            gm_gc = r_gc["g4_mask"]
            gc_bal_g4.append(float(np.sum(r_gc["P_trap"][gm_gc])) if np.any(gm_gc) else 0.0)
            s0_f = m5.compute_sequence_mutation_profile(f_gc, r_gc, ms, ciss_df, env_df, "flat", "off", "none")["total_cum90"]
            s2_f = m5.compute_sequence_mutation_profile(f_gc, r_gc, ms, ciss_df, env_df, "flat", "earth_50uT", "none")["total_cum90"]
            gc_bal_s2a.append(100.0 * (s2_f - s0_f) / s0_f)

            f_dn = m5.dinucleotide_shuffle(seq, rng)
            r_dn = m5.solve_gksl_hole_transport(f_dn)
            gm_dn = r_dn["g4_mask"]
            dinuc_g4.append(float(np.sum(r_dn["P_trap"][gm_dn])) if np.any(gm_dn) else 0.0)
            s0_d = m5.compute_sequence_mutation_profile(f_dn, r_dn, ms, ciss_df, env_df, "flat", "off", "none")["total_cum90"]
            s2_d = m5.compute_sequence_mutation_profile(f_dn, r_dn, ms, ciss_df, env_df, "flat", "earth_50uT", "none")["total_cum90"]
            dinuc_s2a.append(100.0 * (s2_d - s0_d) / s0_d)
            if not np.any(gm_dn):
                dinuc_zero_g4 += 1
                if g4_free_fake_seq is None:
                    g4_free_fake_seq = f_dn
                    g4_free_fake_res = r_dn

            f_mn = m5.mononucleotide_shuffle(seq, rng)
            r_mn = m5.solve_gksl_hole_transport(f_mn)
            gm_mn = r_mn["g4_mask"]
            mono_g4.append(float(np.sum(r_mn["P_trap"][gm_mn])) if np.any(gm_mn) else 0.0)

        if g4_free_fake_seq is None:
            for _ in range(50):
                cand = m5.strand_balanced_gc_fake(seq, rng)
                rc = m5.solve_gksl_hole_transport(cand)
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
            "rc_sym_err": rc_err,
            "real_g4_trap_share_pct": 100.0 * real_g4_share,
            "no_g4_bonus_trap_share_pct": 100.0 * nobonus_g4_share,
            "rate_norm_g4_share_pct": 100.0 * rn_g4_share,
            "uncoupled_g4_share_pct": 100.0 * unc_g4_share,
            "gc_bal_fake_g4_mean_pct": 100.0 * float(np.mean(gc_bal_g4)),
            "perm_p_gc_bal_g4": p_gc_g4,
            "dinuc_fake_g4_mean_pct": 100.0 * float(np.mean(dinuc_g4)),
            "dinuc_zero_g4_count": dinuc_zero_g4,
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
                run_ablation_suite(
                    g4_free_fake_seq, g4_free_fake_res, ms, ciss_df, env_df,
                    f"{lid}_G4FreeFake", f"{item['label']} (G4-Free Fake)"
                )
            )

    rvf_df = pd.DataFrame(rvf_rows)
    abl_df = pd.DataFrame(ablation_rows)
    rvf_df.to_csv(OUT_DIR / "cry1_real_vs_fake_circuits.csv", index=False)
    abl_df.to_csv(OUT_DIR / "cry1_external_signal_ablation_S0_S7.csv", index=False)

    print("\n=== REAL VS FAKE HUMAN CRY1 CIRCUITS (DAVIES-GKSL + NO-G4-BONUS + RATENORM) ===")
    cols_show = [
        "locus_id", "gc_pct", "real_g4_sites", "real_g4_trap_share_pct",
        "no_g4_bonus_trap_share_pct", "rate_norm_g4_share_pct",
        "dinuc_fake_g4_mean_pct", "perm_p_dinuc_g4", "real_S2a_50uT_CISS_pct", "real_S6_rel_pct"
    ]
    print(rvf_df[cols_show].to_string(index=False))

    # 5. Non-Local 5-30 bp Single-Site Circuit-Breaker Perturbation (NaN for undefined localized ratios)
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
            r_wt = m5.solve_gksl_hole_transport(seq_wt, rho0_diag=rho0)
            r_sub = m5.solve_gksl_hole_transport(seq_mut, rho0_diag=rho0)
            r_mm = m5.solve_gksl_hole_transport(seq_wt, rho0_diag=rho0, mismatch_pos=x0)
            r_u_wt = m5.solve_gksl_hole_transport(seq_wt, rho0_diag=rho0, uncoupled_null=True)
            r_u_sub = m5.solve_gksl_hole_transport(seq_mut, rho0_diag=rho0, uncoupled_null=True)

            s6_wt = m5.compute_sequence_mutation_profile(seq_wt, r_wt, ms, ciss_df, env_df, "aged_0_90", "earth_50uT", "Sea_Level_0m")["site_cum90"]
            s6_sub = m5.compute_sequence_mutation_profile(seq_mut, r_sub, ms, ciss_df, env_df, "aged_0_90", "earth_50uT", "Sea_Level_0m")["site_cum90"]
            s7_wt = m5.compute_sequence_mutation_profile(seq_wt, r_wt, ms, ciss_df, env_df, "antiphase", "hmf_0p5uT", "Mars_1000d_GCR")["site_cum90"]
            s7_sub = m5.compute_sequence_mutation_profile(seq_mut, r_sub, ms, ciss_df, env_df, "antiphase", "hmf_0p5uT", "Mars_1000d_GCR")["site_cum90"]

            for i in range(60):
                dist = i - x0
                in_dist = 5 <= abs(dist) <= 30
                p_wt = float(r_wt["P_trap"][i])
                p_sub = float(r_sub["P_trap"][i])
                p_mm = float(r_mm["P_trap"][i])
                p_uwt = float(r_u_wt["P_trap"][i])
                p_usub = float(r_u_sub["P_trap"][i])

                rel_sub = 100.0 * (p_sub - p_wt) / p_wt if p_wt > 1e-12 else np.nan
                rel_mm = 100.0 * (p_mm - p_wt) / p_wt if p_wt > 1e-12 else np.nan
                rel_unc = 100.0 * (p_usub - p_uwt) / p_uwt if p_uwt > 1e-12 else np.nan
                rel_s6 = 100.0 * (s6_sub[i] - s6_wt[i]) / s6_wt[i] if s6_wt[i] > 1e-12 else np.nan
                rel_s7 = 100.0 * (s7_sub[i] - s7_wt[i]) / s7_wt[i] if s7_wt[i] > 1e-12 else np.nan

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
                    "P_trap_WT": p_wt,
                    "P_trap_Sub": p_sub,
                    "P_trap_Mismatch": p_mm,
                    "abs_delta_Sub": p_sub - p_wt,
                    "abs_delta_Mismatch": p_mm - p_wt,
                    "abs_delta_Uncoupled": p_usub - p_uwt,
                    "rel_delta_Sub_pct": float(rel_sub) if np.isfinite(rel_sub) else np.nan,
                    "rel_delta_Mismatch_pct": float(rel_mm) if np.isfinite(rel_mm) else np.nan,
                    "rel_delta_Uncoupled_pct": float(rel_unc) if np.isfinite(rel_unc) else np.nan,
                    "S6_Earth_site_rel_shift_pct": float(rel_s6) if np.isfinite(rel_s6) else np.nan,
                    "S7_Mars_site_rel_shift_pct": float(rel_s7) if np.isfinite(rel_s7) else np.nan,
                })

        sub_df = pd.DataFrame([r for r in cb_rows if r["locus_id"] == target_lid])
        cb_summary[target_lid] = {}
        print(f"\n=== CIRCUIT-BREAKER REWIRING: {target_lid} ({mut_label}, WT G4={int(np.sum(res_wt_u['g4_mask']))} -> Mut G4={int(np.sum(m5.find_g4_mask(seq_mut)))}) ===")
        for mname in sub_df["injection_mode"].unique():
            d = sub_df[(sub_df["injection_mode"] == mname) & (sub_df["in_distal_5_30bp"]) & (sub_df["P_trap_WT"] > 1e-3)]
            if len(d) == 0:
                d = sub_df[(sub_df["injection_mode"] == mname) & (sub_df["in_distal_5_30bp"]) & (sub_df["rel_delta_Sub_pct"].notna())]
            top_sub = d.loc[d["rel_delta_Sub_pct"].abs().idxmax()]
            top_mm = d.loc[d["rel_delta_Mismatch_pct"].abs().idxmax()]
            max_unc_abs = float(sub_df[(sub_df["injection_mode"] == mname) & (sub_df["in_distal_5_30bp"])]["abs_delta_Uncoupled"].abs().max())
            print(
                f"  {mname:26s}: max distal Sub shift = {top_sub['rel_delta_Sub_pct']:+7.2f}% at site {int(top_sub['site_1idx'])} "
                f"({int(top_sub['dist_bp']):+d} bp; S6={top_sub['S6_Earth_site_rel_shift_pct']:+6.2f}%, S7={top_sub['S7_Mars_site_rel_shift_pct']:+6.2f}%)"
                f" | max Mismatch = {top_mm['rel_delta_Mismatch_pct']:+6.2f}% at site {int(top_mm['site_1idx'])} ({int(top_mm['dist_bp']):+d} bp)"
                f" | Uncoupled null max|abs| = {max_unc_abs:.2e}"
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
                "uncoupled_null_max_abs": max_unc_abs,
            }

    cb_df = pd.DataFrame(cb_rows)
    cb_df.to_csv(OUT_DIR / "cry1_circuit_breaker_rewiring.csv", index=False)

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
    print("\n=== EXTERNAL-SIGNAL ABLATION (S0-S7d): CRY1 Loci vs G4-Free Fake ===")
    print(comp.to_string())

    summary = {
        "gene": "CRY1 (Homo sapiens, Entrez 1407, ENSG00000008405, UniProt Q16526)",
        "refseq_genomic": "NC_000012.12:106991364-107093857 (-)",
        "refseq_mrna": "NM_004075.5",
        "refseq_protein": "NP_004066.1 (586 aa, Clade B mammalian cryptochrome)",
        "solver": "Davies_GKSL_exact_eigenbasis_KMS_310.15K",
        "gksl_max_prob_sum_err": max_prob_err,
        "gksl_max_rc_sym_err": max_rc_err,
        "gksl_min_eig_norm": min_eig_all,
        "allele_convention": "single_copy_haploid_reference_length (multiply by 2 for diploid two-allele cell total)",
        "gene_90yr_polb_per_1M_single_copy": gene_90yr_1M_haploid,
        "gene_90yr_oqs_per_1M_single_copy": gene_oqs_90yr_1M_haploid,
        "gene_90yr_polb_per_1M_diploid": 2.0 * gene_90yr_1M_haploid,
        "cds_90yr_polb_per_1M_single_copy": cds_90yr_1M_haploid,
        "cds_90yr_oqs_per_1M_single_copy": cds_oqs_90yr_1M_haploid,
        "cds_90yr_polb_per_1M_diploid": 2.0 * cds_90yr_1M_haploid,
        "circuit_breaker": cb_summary,
    }
    (OUT_DIR / "cry1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 6. Publication-Grade 3-Panel Supplementary Figure S2 (PNG + SVG)
    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.0,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.9), dpi=300)

    ax = axes[0]
    show_cids = [
        "S1a_Circadian_Aligned_Only", "S1c_Circadian_Aged90_Only",
        "S2a_Geomagnetic_50uT_Oriented", "S2b_Geomagnetic_PolarityFlip",
        "S2d_Geomagnetic_50uT_Isotropic", "S3_Quiet_Sq_50nT_Null",
        "S4b_Cosmic_SeaLevel_Only", "S5_Excluded_Neutrino_SRGR",
        "S6_Full_Earth_SeaLevel", "S7c_Mars_1000d_WholeLife",
        "S7a_Full_ISS_LEO_AnnualRate", "S7b_Full_Mars_GCR_AnnualRate",
    ]
    short_lbl = [
        "S1a: Circadian Aligned", "S1c: Circadian 0–90 yr",
        "S2a: +50 µT Oriented 75°", "S2b: −50 µT Oriented Flip",
        "S2d: 50 µT 3D Isotropic", "S3: Quiet 50 nT Sq (Null)",
        "S4b: Cosmic Sea Level", "S5: Neutrino+SR/GR (Null)",
        "S6: Full Earth (Sea)", "S7c: Mars 1,000-d Whole-Life",
        "S7a: ISS 40 µT (Annualized)", "S7b: Mars GCR (Annualized)",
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
    ax.set_xscale("symlog", linthresh=5.0)
    ax.set_xlim(-12, 320)
    ax.set_yticks(y)
    ax.set_yticklabels(short_lbl)
    ax.invert_yaxis()
    ax.set_xlabel("Predicted 90-yr Shift vs. S0 OFF (%, symlog)")
    ax.set_title("A. CRY1 External-Signal Ablation")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=1, frameon=True, framealpha=0.95, fontsize=7.0)
    ax.grid(axis="x", ls=":", alpha=0.45)

    ax = axes[1]
    l_short = ["L1 Prox\nProm G4", "L2 Distal\nSuper-G4", "L3 Prom\nE-box", "L4 Intron1\nG4", "L5 Exon7\nFAD CDS", "L6 Intron1\nAT Ctrl"]
    x = np.arange(len(l_short))
    w = 0.26
    real_g4_v = rvf_df["real_g4_trap_share_pct"].values
    nobon_g4_v = rvf_df["no_g4_bonus_trap_share_pct"].values
    fake_g4_v = rvf_df["gc_bal_fake_g4_mean_pct"].values
    ax.bar(x - w, real_g4_v, width=w, color="#1d4ed8", label="Davies–GKSL Full G4 Share (%)")
    ax.bar(x, nobon_g4_v, width=w, color="#0ea5e9", label="Davies–GKSL No-G4-Bonus (%)")
    ax.bar(x + w, fake_g4_v, width=w, color="#cbd5e1", edgecolor="#475569", lw=0.6, label="GC-Balanced Duplex Fake (%)")
    for xi, (rv, nb, pv) in enumerate(zip(real_g4_v, nobon_g4_v, rvf_df["perm_p_dinuc_g4"].values)):
        if rv > 1.0:
            ax.text(xi - w / 2, max(rv, nb) + 2.2, f"{rv:.1f}%\n(noB {nb:.1f}%)\ndinuc p={pv:.3f}",
                    ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#1e3a8a")
        else:
            ax.text(xi, 2.2, "0% G4\n(0% CISS)", ha="center", va="bottom", fontsize=6.2, color="#64748b")
    ax.set_xlim(-0.75, 5.7)
    ax.set_ylim(0, 128)
    ax.set_xticks(x)
    ax.set_xticklabels(l_short, fontsize=7.1)
    ax.set_ylabel("Predicted Hole Trapping in G4 Mask (%)")
    ax.set_title("B. Six Native CRY1 Loci vs. Ablations")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, frameon=True, framealpha=0.95, fontsize=7.0)
    ax.grid(axis="y", ls=":", alpha=0.45)

    ax = axes[2]
    d1_u = cb_df[(cb_df["locus_id"] == "CRY1_L1_ProxProm_G4") & (cb_df["injection_mode"] == "Uniform_WholeLocus")]
    d1_l = cb_df[(cb_df["locus_id"] == "CRY1_L1_ProxProm_G4") & (cb_df["injection_mode"].str.startswith("Localized"))]
    d2_u = cb_df[(cb_df["locus_id"] == "CRY1_L2_DistalProm_SuperG4") & (cb_df["injection_mode"] == "Uniform_WholeLocus")]
    d2_l = cb_df[(cb_df["locus_id"] == "CRY1_L2_DistalProm_SuperG4") & (cb_df["injection_mode"].str.startswith("Localized"))]
    m1_u = d1_u[(d1_u["P_trap_WT"] > 1e-3) & (d1_u["rel_delta_Sub_pct"].notna())]
    m1_l = d1_l[(d1_l["P_trap_WT"] > 1e-3) & (d1_l["rel_delta_Sub_pct"].notna())]
    m2_u = d2_u[(d2_u["P_trap_WT"] > 1e-3) & (d2_u["rel_delta_Sub_pct"].notna())]
    m2_l = d2_l[(d2_l["P_trap_WT"] > 1e-3) & (d2_l["rel_delta_Sub_pct"].notna())]
    ax.axvspan(-30, -5, color="#e0f2fe", alpha=0.45, label="Distal 5–30 bp window")
    ax.axvspan(5, 30, color="#e0f2fe", alpha=0.45)
    ax.axhline(0.0, color="#dc2626", ls="--", lw=1.0, label="Uncoupled null (t=0): 0.00%")
    ax.plot(m1_u["dist_bp"], m1_u["rel_delta_Sub_pct"], "o-", ms=3.0, lw=1.1, color="#1d4ed8",
            label=f"L1 ({m1_u['mutation'].iloc[0]}, unif., {int(m1_u['g4_sites_wt'].iloc[0])}→{int(m1_u['g4_sites_mut'].iloc[0])} G4)")
    ax.plot(m1_l["dist_bp"], m1_l["rel_delta_Sub_pct"], "s-", ms=2.4, lw=0.9, color="#0284c7", alpha=0.85,
            label=f"L1 ({m1_l['mutation'].iloc[0]}, local)")
    ax.plot(m2_u["dist_bp"], m2_u["rel_delta_Sub_pct"], "^-", ms=2.8, lw=0.95, color="#7b2cbf", alpha=0.85,
            label=f"L2 ({m2_u['mutation'].iloc[0]}, unif., {int(m2_u['g4_sites_wt'].iloc[0])}→{int(m2_u['g4_sites_mut'].iloc[0])} G4)")
    ax.plot(m2_l["dist_bp"], m2_l["rel_delta_Sub_pct"], "v--", ms=2.4, lw=0.9, color="#c026d3", alpha=0.85,
            label=f"L2 ({m2_l['mutation'].iloc[0]}, local)")
    y_all = np.concatenate([
        m1_u["rel_delta_Sub_pct"].values,
        m1_l["rel_delta_Sub_pct"].values,
        m2_u["rel_delta_Sub_pct"].values,
        m2_l["rel_delta_Sub_pct"].values,
    ])
    y_lo = min(-110.0, float(np.nanmin(y_all)) - 12.0)
    y_hi = max(110.0, float(np.nanmax(y_all)) + 15.0)
    ax.set_xlim(-32, 32)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel("Distance from Single-Site Circuit Breaker (bp)")
    ax.set_ylabel("Predicted Distal Shift ΔP/P (%)")
    ax.set_title("C. Predicted Non-Local 5–30 bp Rewiring")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=True, framealpha=0.95, fontsize=6.3, columnspacing=0.8)
    ax.grid(ls=":", alpha=0.45)

    fig.subplots_adjust(left=0.13, right=0.985, top=0.92, bottom=0.27, wspace=0.28)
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
    print(f"\nSaved CRY1 v2.0.0 outputs | max_prob_err={max_prob_err:.2e}, max_rc_err={max_rc_err:.2e}, min_eig={min_eig_all:.4f}")


if __name__ == "__main__":
    main()
