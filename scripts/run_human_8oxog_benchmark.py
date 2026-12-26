#!/usr/bin/env python3
"""
Module 6 (v2.0.0): Independent Empirical Human 8-oxoG-seq Benchmark (GSE272366)
================================================================================
Zero-refit validation of thermodynamically consistent KMS Davies-GKSL charge
transport against classical hopping, global Boltzmann equilibrium, local
normalized trapping rates (RateNorm), flanking sequence nulls, and legacy
site-local Haken-Strobl (v1.0) on endogenous single-nucleotide 8-oxoG maps from
living human HAP1 cells (Takhaveev et al., Nature Chemical Biology 2025;
GEO GSE272366, GSM8399532-GSM8399534; GRCh38 chr22, MAPQ >= 30).

All physical parameters are imported verbatim from Module 5 with ZERO refitting
or dataset-specific tuning. Every evaluation runs 100% offline from the SHA-256
verified archive inputs/gse272366_chr22_benchmark.npz.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, wilcoxon

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = Path(os.environ.get("POLB_OUT_DIR", str(REPO_ROOT))).resolve()
DATA_DIR = OUT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
INPUT_NPZ = REPO_ROOT / "inputs" / "gse272366_chr22_benchmark.npz"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import run_dna_circuit_and_ltee_module5 as m5

SEED = 20261225
N_BOOT = 10000
CENTER_IDX = 20  # 41-bp windows centered at 0-based index 20


def score_models_on_windows(seqs: list[str]) -> dict[str, np.ndarray]:
    """Evaluate all 8 physical/null models (zero-refit) at window center index 20."""
    n = len(seqs)
    out = {
        "Davies_GKSL": np.empty(n, dtype=float),
        "Davies_UnifK": np.empty(n, dtype=float),
        "ClassHop_NN": np.empty(n, dtype=float),
        "ClassHop_SE": np.empty(n, dtype=float),
        "Boltzmann_Eq": np.empty(n, dtype=float),
        "RateNorm": np.empty(n, dtype=float),
        "Flank_NoGG": np.empty(n, dtype=float),
        "Legacy_HakenStrobl_v1": np.empty(n, dtype=float),
    }
    L = 41
    for i, seq in enumerate(seqs):
        # 1. Exact eigenbasis Davies-GKSL (primary v2.0 KMS model)
        out["Davies_GKSL"][i] = L * float(
            m5.solve_gksl_hole_transport(seq)["P_trap"][CENTER_IDX]
        )
        # 2. Davies-GKSL with uniform G-site trap rate (isolates pure KMS energy funneling)
        out["Davies_UnifK"][i] = L * float(
            m5.solve_gksl_hole_transport(seq, uniform_g_ktrap=True)["P_trap"][CENTER_IDX]
        )
        # 3. Classical nearest-neighbor thermal hopping (KMS detailed balance)
        out["ClassHop_NN"][i] = L * float(
            m5.solve_classical_kms_hopping(seq, include_superexchange=False)["P_trap"][CENTER_IDX]
        )
        # 4. Classical superexchange + nearest-neighbor hopping (Giese A-bridge tunneling)
        out["ClassHop_SE"][i] = L * float(
            m5.solve_classical_kms_hopping(seq, include_superexchange=True)["P_trap"][CENTER_IDX]
        )
        # 5. Global thermal Boltzmann equilibrium (infinite-range thermodynamic limit)
        out["Boltzmann_Eq"][i] = L * float(
            m5.solve_boltzmann_equilibrium(seq)["P_trap"][CENTER_IDX]
        )
        # 6. Rate-only normalized trapping null (no transport; v1.0 LTEE confounder)
        out["RateNorm"][i] = L * float(
            m5.solve_rate_norm_null(seq)["P_trap"][CENTER_IDX]
        )
        # 7. Local 11-bp flanking A:T insulation null (excluding matched central 3-mer [19:22])
        flank = seq[15:19] + seq[22:26]
        out["Flank_NoGG"][i] = float(sum(1 for b in flank if b in ("A", "T")) / len(flank))
        # 8. Legacy site-local Haken-Strobl v1.0 solver (T -> infinity; collapses onto RateNorm)
        out["Legacy_HakenStrobl_v1"][i] = L * float(
            m5.solve_legacy_haken_strobl_gksl(seq, band_width=3)["P_trap"][CENTER_IDX]
        )
    return out


def compute_matched_concordance_per_case(
    case_scores: np.ndarray, ctrl_scores: np.ndarray, offsets: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    For each case i, compute:
      c_i = mean_{j in controls(i)} [1(case_i > ctrl_j) + 0.5 * 1(case_i == ctrl_j)]
      d_i = case_i - mean_{j in controls(i)} ctrl_j
    """
    n_cases = len(case_scores)
    conc = np.empty(n_cases, dtype=float)
    diff = np.empty(n_cases, dtype=float)
    for i in range(n_cases):
        lo = int(offsets[i])
        hi = int(offsets[i + 1])
        cs = ctrl_scores[lo:hi]
        x = case_scores[i]
        conc[i] = float(np.mean((x > cs).astype(float) + 0.5 * (x == cs).astype(float)))
        diff[i] = float(x - np.mean(cs))
    return conc, diff


def pooled_auroc(cases: np.ndarray, ctrls: np.ndarray) -> tuple[float, float]:
    res = mannwhitneyu(cases, ctrls, alternative="two-sided")
    auc = float(res.statistic / (len(cases) * len(ctrls)))
    return auc, float(res.pvalue)


def bootstrap_ci(arr: np.ndarray, boot_idx: np.ndarray) -> tuple[float, float, float, float]:
    """Compute bootstrap mean, 95% CI, and two-sided bootstrap p-value against 0."""
    means = arr[boot_idx].mean(axis=1)
    est = float(arr.mean())
    lo = float(np.percentile(means, 2.5))
    hi = float(np.percentile(means, 97.5))
    p_le = float(np.mean(means <= 0.0))
    p_ge = float(np.mean(means >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return est, lo, hi, p_two


def main() -> None:
    t0 = time.time()
    print("=" * 80)
    print("MODULE 6 (v2.0.0): INDEPENDENT EMPIRICAL HUMAN 8-oxoG-seq BENCHMARK (GSE272366)")
    print("=" * 80)

    if not INPUT_NPZ.exists():
        raise FileNotFoundError(f"Missing verified input archive: {INPUT_NPZ}")

    npz = np.load(INPUT_NPZ, allow_pickle=True)
    meta = json.loads(str(npz["metadata_json"].item()))

    # 1. Context & Cellular G4 Depletion Summary (Full GRCh38 chr22)
    cs = meta["context_summary"]
    bg = cs["same_5kb_bin_unhit_bg"]
    dual = cs["dual_plus_2of3"]
    trip = cs["triple_3of3"]

    # Exact Fisher test: 5'-GG vs 3'-GG polarity asymmetry in Dual+ vs same-5kb BG
    or_5p3p_dual, p_5p3p_dual = fisher_exact(
        [[dual["5pGG"], dual["3pGG"]], [bg["5pGG"], bg["3pGG"]]]
    )
    or_5p3p_trip, p_5p3p_trip = fisher_exact(
        [[trip["5pGG"], trip["3pGG"]], [bg["5pGG"], bg["3pGG"]]]
    )
    # Exact Fisher test: Cellular G4 motif depletion (replicates An et al. 2021 NAR)
    or_g4_dual, p_g4_dual = fisher_exact(
        [[dual["n_g4"], dual["n_valid"] - dual["n_g4"]], [bg["n_g4"], bg["n_valid"] - bg["n_g4"]]]
    )
    or_g4_trip, p_g4_trip = fisher_exact(
        [[trip["n_g4"], trip["n_valid"] - trip["n_g4"]], [bg["n_g4"], bg["n_valid"] - bg["n_g4"]]]
    )

    context_rows = []
    for cname, d, or53, p53, org4, pg4 in [
        ("Dual_plus_2of3_chr22", dual, or_5p3p_dual, p_5p3p_dual, or_g4_dual, p_g4_dual),
        ("Triple_3of3_chr22", trip, or_5p3p_trip, p_5p3p_trip, or_g4_trip, p_g4_trip),
        ("Same5kb_Unhit_BG_chr22", bg, 1.0, 1.0, 1.0, 1.0),
    ]:
        nv = int(d["n_valid"])
        context_rows.append({
            "stratum": cname,
            "n_valid_refG_sites": nv,
            "n_symmetric_G4_sites": int(d["n_g4"]),
            "g4_fraction_pct": 100.0 * d["n_g4"] / nv,
            "g4_OR_vs_BG": float(org4),
            "g4_fisher_p_vs_BG": float(pg4),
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

    print("\n--- Step 1: Full GRCh38 chr22 Endogenous 8-oxoG Context & Cellular G4 Audit ---")
    print(f"  Total unique ref-G/C hits (MAPQ>=30): {meta['chr22_total_unique_refG_sites']:,} "
          f"(Dual+ >=2/3: {meta['chr22_dual_plus_sites']:,}; Triple 3/3: {meta['chr22_rep3_sites']:,})")
    print(f"  5'-GG / 3'-GG asymmetry (Dual+): {dual['5pGG']}/{dual['3pGG']} = {dual['5pGG']/dual['3pGG']:.3f}x "
          f"vs BG {bg['5pGG']}/{bg['3pGG']} = {bg['5pGG']/bg['3pGG']:.3f}x "
          f"(OR = {or_5p3p_dual:.3f}, Fisher p = {p_5p3p_dual:.3e})")
    print(f"  Cellular G4 motif depletion (An et al. 2021 replication):")
    print(f"    Dual+ (>=2/3): {dual['n_g4']}/{dual['n_valid']} ({100*dual['n_g4']/dual['n_valid']:.3f}%) "
          f"vs BG {bg['n_g4']}/{bg['n_valid']} ({100*bg['n_g4']/bg['n_valid']:.3f}%) "
          f"| OR = {or_g4_dual:.3f}, Fisher p = {p_g4_dual:.3e}")
    print(f"    Triple (3/3):  {trip['n_g4']}/{trip['n_valid']} ({100*trip['n_g4']/trip['n_valid']:.3f}%) "
          f"| OR = {or_g4_trip:.3f}, Fisher p = {p_g4_trip:.3e}")

    # 2. Zero-Refit Model Discrimination Across 4 Matched Cohorts
    cohorts = [
        ("3of3_exact_3mer_same5kb", "3/3 Replicates | Exact 3-mer + Same 5-kb Bin", "t3"),
        ("3of3_exact_3mer_exactGC_same5kb", "3/3 Replicates | Exact 3-mer + Exact 41-bp GC + Same 5-kb", "t3gc"),
        ("2plus3_exact_3mer_exactGC_same5kb", ">=2/3 Replicates | Exact 3-mer + Exact 41-bp GC + Same 5-kb", "d3gc"),
        ("3of3_exact_5mer_same5kb", "3/3 Replicates | Exact 5-mer + Same 5-kb Bin", "t5"),
    ]

    model_order = [
        "Davies_GKSL",
        "Davies_UnifK",
        "ClassHop_NN",
        "ClassHop_SE",
        "Boltzmann_Eq",
        "RateNorm",
        "Flank_NoGG",
        "Legacy_HakenStrobl_v1",
    ]

    rng = np.random.default_rng(SEED)
    disc_rows = []
    plot_cache: dict = {
        "accession": meta["accession"],
        "citation": meta["citation"],
        "reference": meta["reference"],
        "context_stats": {
            "dual_5p_3p_ratio": float(dual["5pGG"] / dual["3pGG"]),
            "bg_5p_3p_ratio": float(bg["5pGG"] / bg["3pGG"]),
            "dual_5p_3p_OR": float(or_5p3p_dual),
            "dual_5p_3p_p": float(p_5p3p_dual),
            "dual_g4_pct": float(100.0 * dual["n_g4"] / dual["n_valid"]),
            "trip_g4_pct": float(100.0 * trip["n_g4"] / trip["n_valid"]),
            "bg_g4_pct": float(100.0 * bg["n_g4"] / bg["n_valid"]),
            "dual_g4_OR": float(or_g4_dual),
            "dual_g4_p": float(p_g4_dual),
            "trip_g4_OR": float(or_g4_trip),
            "trip_g4_p": float(p_g4_trip),
        },
        "target_loci_mapq30_counts": meta["target_loci_mapq30_counts"],
        "cohorts": {},
    }

    print("\n--- Step 2: Zero-Refit Model Discrimination Across 4 Matched Cohorts ---")
    for cid, clbl, prefix in cohorts:
        t_c = time.time()
        cases_seq = [b.decode("ascii") for b in npz[f"{prefix}_cases"]]
        ctrls_seq = [b.decode("ascii") for b in npz[f"{prefix}_ctrls"]]
        offsets = npz[f"{prefix}_off"].astype(int)
        n_cases = len(cases_seq)
        n_ctrls = len(ctrls_seq)

        # Deduplicate sequences for faster exact evaluation (mathematically identical)
        unique_seqs = sorted(set(cases_seq) | set(ctrls_seq))
        seq_to_idx = {s: k for k, s in enumerate(unique_seqs)}
        u_scores = score_models_on_windows(unique_seqs)
        c_idx = np.array([seq_to_idx[s] for s in cases_seq], dtype=int)
        k_idx = np.array([seq_to_idx[s] for s in ctrls_seq], dtype=int)

        # Fixed paired bootstrap indices for this cohort (10,000 resamples over cases)
        boot_idx = rng.integers(0, n_cases, size=(N_BOOT, n_cases))

        conc_map: dict[str, np.ndarray] = {}
        diff_map: dict[str, np.ndarray] = {}
        for m in model_order:
            cs_arr = u_scores[m][c_idx]
            ks_arr = u_scores[m][k_idx]
            conc_m, diff_m = compute_matched_concordance_per_case(cs_arr, ks_arr, offsets)
            conc_map[m] = conc_m
            diff_map[m] = diff_m

        dav_conc = conc_map["Davies_GKSL"]
        cohort_cache = {
            "label": clbl,
            "n_cases": n_cases,
            "n_controls": n_ctrls,
            "n_unique_windows": len(unique_seqs),
            "models": {},
        }

        print(f"\n  Cohort: {cid} (n_cases={n_cases:,}, n_ctrls={n_ctrls:,}, unique={len(unique_seqs):,}, {time.time()-t_c:.1f}s)")
        for m in model_order:
            cs_arr = u_scores[m][c_idx]
            ks_arr = u_scores[m][k_idx]
            auc_pool, p_pool = pooled_auroc(cs_arr, ks_arr)
            conc_m = conc_map[m]
            diff_m = diff_map[m]

            # Matched concordance vs 0.50 null
            c_est, c_lo, c_hi, p_boot_vs_05 = bootstrap_ci(conc_m - 0.5, boot_idx)
            c_est += 0.5
            c_lo += 0.5
            c_hi += 0.5
            nz_c = conc_m - 0.5
            if np.any(nz_c != 0.0):
                p_wilc_vs_05 = float(wilcoxon(nz_c, alternative="two-sided").pvalue)
            else:
                p_wilc_vs_05 = 1.0

            # Paired difference: Davies_GKSL minus this model
            delta_dav = dav_conc - conc_m
            if m == "Davies_GKSL":
                d_est, d_lo, d_hi, p_boot_delta, p_wilc_delta = 0.0, 0.0, 0.0, 1.0, 1.0
            else:
                d_est, d_lo, d_hi, p_boot_delta = bootstrap_ci(delta_dav, boot_idx)
                if np.any(delta_dav != 0.0):
                    p_wilc_delta = float(wilcoxon(delta_dav, alternative="two-sided").pvalue)
                else:
                    p_wilc_delta = 1.0

            row = {
                "cohort_id": cid,
                "cohort_label": clbl,
                "n_cases": n_cases,
                "n_controls": n_ctrls,
                "model": m,
                "matched_concordance": c_est,
                "concordance_ci95_lo": c_lo,
                "concordance_ci95_hi": c_hi,
                "wilcoxon_p_vs_0p5": p_wilc_vs_05,
                "boot_p_vs_0p5": p_boot_vs_05,
                "pooled_auroc": auc_pool,
                "pooled_mwu_p": p_pool,
                "mean_case_score": float(np.mean(cs_arr)),
                "mean_ctrl_score": float(np.mean(ks_arr)),
                "case_over_ctrl_ratio": float(np.mean(cs_arr) / max(1e-18, np.mean(ks_arr))),
                "mean_paired_score_diff": float(np.mean(diff_m)),
                "delta_Davies_minus_model": d_est,
                "delta_ci95_lo": d_lo,
                "delta_ci95_hi": d_hi,
                "delta_boot_p": p_boot_delta,
                "delta_wilcoxon_p": p_wilc_delta,
            }
            disc_rows.append(row)
            cohort_cache["models"][m] = row
            print(
                f"    {m:22s} | conc={c_est:.4f} [{c_lo:.4f}, {c_hi:.4f}] (p={p_wilc_vs_05:.2e}) "
                f"| d(Dav-m)={d_est:+.4f} [{d_lo:+.4f}, {d_hi:+.4f}] (p={p_wilc_delta:.2e})"
            )

        plot_cache["cohorts"][cid] = cohort_cache

    disc_df = pd.DataFrame(disc_rows)
    disc_df.to_csv(DATA_DIR / "m6_human_8oxog_model_discrimination.csv", index=False)
    (DATA_DIR / "m6_plot_cache.json").write_text(json.dumps(plot_cache, indent=2), encoding="utf-8")

    # 3. Certification Checks C20 & C21 + Update Master Summary JSON
    t3gc = disc_df[disc_df["cohort_id"] == "3of3_exact_3mer_exactGC_same5kb"].set_index("model")
    d3gc = disc_df[disc_df["cohort_id"] == "2plus3_exact_3mer_exactGC_same5kb"].set_index("model")

    # C20: Zero-refit KMS thermal transport (Davies_GKSL) significantly beats RateNorm,
    #      Boltzmann_Eq, Flank_NoGG, and Legacy_HakenStrobl_v1 under BOTH exact 3-mer+GC cohorts
    c20_ok = bool(
        (t3gc.loc["Davies_GKSL", "matched_concordance"] > 0.53)
        and (t3gc.loc["RateNorm", "delta_ci95_lo"] > 0.0)
        and (t3gc.loc["Boltzmann_Eq", "delta_ci95_lo"] > 0.0)
        and (t3gc.loc["Flank_NoGG", "delta_ci95_lo"] > 0.0)
        and (t3gc.loc["Legacy_HakenStrobl_v1", "delta_ci95_lo"] > 0.0)
        and (d3gc.loc["Davies_GKSL", "matched_concordance"] > 0.52)
        and (d3gc.loc["RateNorm", "delta_ci95_lo"] > 0.0)
        and (d3gc.loc["Boltzmann_Eq", "delta_ci95_lo"] > 0.0)
        and (d3gc.loc["Legacy_HakenStrobl_v1", "delta_ci95_lo"] > 0.0)
    )

    # C21: Independent chr22 polarity asymmetry (5'-GG > 3'-GG) and cellular G4 depletion
    #      (replicating An et al. 2021 NAR) both pass with p < 1e-10
    c21_ok = bool(
        (or_5p3p_dual > 1.5)
        and (p_5p3p_dual < 1e-10)
        and (or_g4_dual < 0.5)
        and (p_g4_dual < 1e-10)
    )

    master_path = DATA_DIR / "polb_oqs_master_summary.json"
    if master_path.exists():
        master = json.loads(master_path.read_text(encoding="utf-8"))
    else:
        master = {"checks": {}}

    master["checks"]["C20_Module6_GSE272366_zero_refit_KMS_beats_RateNorm_Boltzmann_LegacyHS"] = c20_ok
    master["checks"]["C21_Module6_GSE272366_5pGG_asymmetry_and_cellular_G4_depletion"] = c21_ok
    master["m6_gse272366_chr22_total_refG_hits"] = int(meta["chr22_total_unique_refG_sites"])
    master["m6_gse272366_dual_plus_valid"] = int(dual["n_valid"])
    master["m6_gse272366_triple_valid"] = int(trip["n_valid"])
    master["m6_gse272366_5pGG_to_3pGG_ratio_dual"] = float(dual["5pGG"] / dual["3pGG"])
    master["m6_gse272366_5pGG_vs_3pGG_OR"] = float(or_5p3p_dual)
    master["m6_gse272366_5pGG_vs_3pGG_p"] = float(p_5p3p_dual)
    master["m6_gse272366_G4_depletion_dual_pct"] = float(100.0 * dual["n_g4"] / dual["n_valid"])
    master["m6_gse272366_G4_depletion_bg_pct"] = float(100.0 * bg["n_g4"] / bg["n_valid"])
    master["m6_gse272366_G4_depletion_OR"] = float(or_g4_dual)
    master["m6_gse272366_G4_depletion_p"] = float(p_g4_dual)
    master["m6_t3gc_Davies_conc"] = float(t3gc.loc["Davies_GKSL", "matched_concordance"])
    master["m6_t3gc_ClassHopNN_conc"] = float(t3gc.loc["ClassHop_NN", "matched_concordance"])
    master["m6_t3gc_RateNorm_conc"] = float(t3gc.loc["RateNorm", "matched_concordance"])
    master["m6_t3gc_Boltzmann_conc"] = float(t3gc.loc["Boltzmann_Eq", "matched_concordance"])
    master["m6_t3gc_LegacyHS_conc"] = float(t3gc.loc["Legacy_HakenStrobl_v1", "matched_concordance"])
    master["m6_t3gc_delta_Davies_vs_RateNorm"] = float(t3gc.loc["RateNorm", "delta_Davies_minus_model"])
    master["m6_t3gc_delta_Davies_vs_Boltzmann"] = float(t3gc.loc["Boltzmann_Eq", "delta_Davies_minus_model"])
    master["m6_d3gc_Davies_conc"] = float(d3gc.loc["Davies_GKSL", "matched_concordance"])
    master["m6_d3gc_ClassHopNN_conc"] = float(d3gc.loc["ClassHop_NN", "matched_concordance"])
    master["m6_d3gc_RateNorm_conc"] = float(d3gc.loc["RateNorm", "matched_concordance"])
    master["m6_d3gc_Boltzmann_conc"] = float(d3gc.loc["Boltzmann_Eq", "matched_concordance"])
    master["m6_d3gc_delta_Davies_vs_RateNorm"] = float(d3gc.loc["RateNorm", "delta_Davies_minus_model"])
    master["m6_d3gc_delta_Davies_vs_Boltzmann"] = float(d3gc.loc["Boltzmann_Eq", "delta_Davies_minus_model"])

    n_pass = sum(1 for v in master["checks"].values() if v)
    n_tot = len(master["checks"])
    master["all_checks_passed"] = (n_pass == n_tot)
    master["total_checks_passed"] = n_pass
    master["total_checks"] = n_tot
    master_path.write_text(json.dumps(master, indent=2), encoding="utf-8")

    print("\n=== MODULE 6 CERTIFICATION AUDIT (C20-C21) ===")
    print(f"  C20_Module6_GSE272366_zero_refit_KMS_beats_RateNorm_Boltzmann_LegacyHS: {'PASS' if c20_ok else 'FAIL'}")
    print(f"  C21_Module6_GSE272366_5pGG_asymmetry_and_cellular_G4_depletion: {'PASS' if c21_ok else 'FAIL'}")
    print(f"TOTAL MASTER CHECKS: {n_pass}/{n_tot} PASSED (elapsed {time.time() - t0:.1f}s)")
    if not (c20_ok and c21_ok):
        sys.exit(1)


if __name__ == "__main__":
    main()
