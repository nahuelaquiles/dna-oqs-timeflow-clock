#!/usr/bin/env python3
"""
Deterministic Raw-to-Window Preprocessing Pipeline for Human HAP1 8-oxoG-seq
(GSE272366; Takhaveev et al., Nature Chemical Biology 2026, DOI: 10.1038/s41589-025-02052-6).

Converts the three public GEO replicate call files:
  - GSM8399532_HAP1_OG_R1.tsv.gz
  - GSM8399533_HAP1_OG_R2.tsv.gz
  - GSM8399534_HAP1_OG_R3.tsv.gz
together with UCSC GRCh38 chromosome FASTA files (chr22, chr21, chr20) into
fully documented, provenance-complete .npz benchmark archives:
  1. inputs/gse272366_chr22_benchmark.npz             (discovery chromosome: chr22)
  2. inputs/gse272366_chr21_chr20_unseen_benchmark.npz (frozen external validation: chr21, chr20)

Every derived archive stores:
  - Complete per-chromosome raw-to-eligible filter funnel (raw rows, MAPQ>=30,
    canonical reference-G match on + and - strands, rep1/rep2/rep3 unique sites,
    valid 41-bp ACGT windows, exact cohort retention/exclusion counts).
  - Oriented 41-bp windows (oxidized G at 0-based index 20) for cases & controls.
  - Exact 1-based GRCh38 coordinates AND strands for BOTH cases and matched controls
    (enabling overlap-free CV and independent verification of unhit & same-5kb status).
  - Per-case summed MAPQ>=30 read depth across R1/R2/R3 and individual replicate counts.
  - Sequence-intrinsic repeat / low-complexity flags:
      * is_gt_repeat: (GT)_n / (TG)_n microsatellite (>=4 tandem copies or >=16/40 GT/TG dinucs)
      * is_low_complexity: is_gt_repeat OR any 1-6 bp tandem repeat >=12 bp OR dinuc entropy <2.6 bits
  - Five matched same-5kb unhit-G cohorts per chromosome:
      1. t3     : 3/3 replicates, exact central 3-mer (up to 5 controls/case)
      2. t3gc   : 3/3 replicates, exact central 3-mer + exact 41-bp GC (up to 5 controls/case)
      3. d3gc   : >=2/3 replicates (deterministic uniform sample up to 3,000), exact 3-mer + GC (up to 3 controls/case)
      4. t5     : 3/3 replicates, exact central 5-mer (up to 5 controls/case)
      5. t3gcgt : 3/3 replicates, exact central 3-mer + exact 41-bp GC + exact 41-bp (G+T) count (up to 5 controls/case)

Usage:
  python3 scripts/build_gse272366_benchmark.py \\
      --raw-dir /path/to/geo_tsv_gz \\
      --fasta-dir /path/to/hg38_fasta_gz \\
      --out-dir inputs/
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SEED = 20261225
MAPQ_MIN = 30
WIN_HALF = 20
WIN_LEN = 2 * WIN_HALF + 1  # 41 bp
BIN_SIZE = 5000
MAX_DUAL_SAMPLE = 3000

RC_TRANS = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")
VALID_ACGT = frozenset("ACGT")

# Strand-symmetric canonical G4 pattern (identical to Module 5)
G4_PAT = re.compile(r"G{3,}[ACGT]{1,7}G{3,}[ACGT]{1,7}G{3,}[ACGT]{1,7}G{3,}")
# Objective repeat/low-complexity detectors (zero fitting, sequence-intrinsic)
GT_TANDEM_RE = re.compile(r"(?:GT){4,}|(?:TG){4,}")
TANDEM_1_6_RE = re.compile(r"([ACGT]{1,6})\1{2,}")


def revcomp(s: str) -> str:
    return s.translate(RC_TRANS)[::-1]


def load_fasta_gz(path: Path) -> str:
    chunks: list[str] = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith(">"):
                chunks.append(line.strip().upper())
    return "".join(chunks)


def is_gt_repeat(seq: str) -> bool:
    if GT_TANDEM_RE.search(seq):
        return True
    gt_dinucs = sum(1 for i in range(len(seq) - 1) if seq[i : i + 2] in ("GT", "TG"))
    return gt_dinucs >= 16


def dinuc_entropy_bits(seq: str) -> float:
    n = len(seq) - 1
    if n <= 0:
        return 0.0
    counts = Counter(seq[i : i + 2] for i in range(n))
    h = 0.0
    for c in counts.values():
        p = c / n
        h -= p * math.log2(p)
    return h


def is_low_complexity(seq: str) -> bool:
    if is_gt_repeat(seq):
        return True
    for m in TANDEM_1_6_RE.finditer(seq):
        if (m.end() - m.start()) >= 12:
            return True
    if dinuc_entropy_bits(seq) < 2.6:
        return True
    return False


def build_symmetric_g4_bool(seq: str) -> np.ndarray:
    """Boolean array of positions in seq belonging to canonical G4 motifs on either strand."""
    n = len(seq)
    mask = np.zeros(n, dtype=bool)
    for m in G4_PAT.finditer(seq):
        mask[m.start() : m.end()] = True
    rc = revcomp(seq)
    for m in G4_PAT.finditer(rc):
        s_orig = n - m.end()
        e_orig = n - m.start()
        mask[s_orig:e_orig] = True
    return mask


def classify_gg_context(seq41: str) -> str:
    """Classify oriented 41-bp window (center index 20 == 'G') into isoG, 5pGG, 3pGG, midGGG."""
    left = seq41[WIN_HALF - 1]
    right = seq41[WIN_HALF + 1]
    if left == "G" and right == "G":
        return "midGGG"
    if right == "G":
        return "5pGG"
    if left == "G":
        return "3pGG"
    return "isoG"


def parse_replicates_for_chroms(
    raw_dir: Path,
    chroms: list[str],
    chrom_seqs: dict[str, str],
) -> tuple[dict[str, dict[tuple[int, str], list[int]]], dict[str, dict]]:
    """
    Single pass over all three replicate TSV.gz files for requested chromosomes.

    Returns:
      site_counts[chrom][(pos_1based, strand)] = [r1_reads, r2_reads, r3_reads]
      funnel[chrom] = dict of raw -> mapq>=30 -> canonical G/C reference match counts
    """
    rep_files = [
        ("R1", raw_dir / "GSM8399532_HAP1_OG_R1.tsv.gz"),
        ("R2", raw_dir / "GSM8399533_HAP1_OG_R2.tsv.gz"),
        ("R3", raw_dir / "GSM8399534_HAP1_OG_R3.tsv.gz"),
    ]
    target_set = set(chroms)
    site_counts: dict[str, dict[tuple[int, str], list[int]]] = {c: {} for c in chroms}
    funnel: dict[str, dict] = {
        c: {
            "raw_rows_by_rep": {"R1": 0, "R2": 0, "R3": 0},
            "mapq30_rows_by_rep": {"R1": 0, "R2": 0, "R3": 0},
            "non_G_call_dropped_by_rep": {"R1": 0, "R2": 0, "R3": 0},
            "ref_mismatch_dropped_by_rep": {"R1": 0, "R2": 0, "R3": 0},
            "accepted_rows_by_rep": {"R1": 0, "R2": 0, "R3": 0},
        }
        for c in chroms
    }

    for ri, (rname, fp) in enumerate(rep_files):
        if not fp.exists():
            raise FileNotFoundError(f"Missing raw GEO replicate file: {fp}")
        with gzip.open(fp, "rt", encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 5:
                    continue
                ch = parts[0]
                if ch not in target_set:
                    continue
                f = funnel[ch]
                f["raw_rows_by_rep"][rname] += 1
                if int(parts[4]) < MAPQ_MIN:
                    continue
                f["mapq30_rows_by_rep"][rname] += 1
                base_call = parts[3].upper()
                if base_call != "G":
                    f["non_G_call_dropped_by_rep"][rname] += 1
                    continue
                idx0 = int(parts[1])
                st = parts[2]
                seq_ref = chrom_seqs[ch]
                if idx0 < 0 or idx0 >= len(seq_ref):
                    f["ref_mismatch_dropped_by_rep"][rname] += 1
                    continue
                expected_ref = "G" if st == "+" else "C"
                if seq_ref[idx0] != expected_ref:
                    f["ref_mismatch_dropped_by_rep"][rname] += 1
                    continue
                f["accepted_rows_by_rep"][rname] += 1
                pos1 = idx0 + 1
                key = (pos1, st)
                sc = site_counts[ch]
                arr = sc.get(key)
                if arr is None:
                    arr = [0, 0, 0]
                    sc[key] = arr
                arr[ri] += 1

    return site_counts, funnel


def extract_oriented_window(seq_ref: str, pos1: int, strand: str) -> str | None:
    idx0 = pos1 - 1
    if idx0 < WIN_HALF or idx0 + WIN_HALF >= len(seq_ref):
        return None
    w = seq_ref[idx0 - WIN_HALF : idx0 + WIN_HALF + 1]
    if "N" in w:
        return None
    if strand == "-":
        w = revcomp(w)
    if len(w) != WIN_LEN or w[WIN_HALF] != "G":
        return None
    if not set(w).issubset(VALID_ACGT):
        return None
    return w


def build_chrom_benchmark(
    chrom: str,
    seq_ref: str,
    site_counts: dict[tuple[int, str], list[int]],
    funnel: dict,
    rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], dict]:
    """Build all 5 matched cohorts + full context summary for one chromosome."""
    n_len = len(seq_ref)
    g4_mask_chrom = build_symmetric_g4_bool(seq_ref)

    # Partition unique hit sites by replicate support (1, 2, 3)
    hit_positions_set = set(site_counts.keys())
    rep_sites = {1: [], 2: [], 3: []}
    for (pos1, st), cnts in site_counts.items():
        n_rep = int(cnts[0] > 0) + int(cnts[1] > 0) + int(cnts[2] > 0)
        rep_sites[n_rep].append((pos1, st, cnts[0], cnts[1], cnts[2]))

    for k in (1, 2, 3):
        rep_sites[k].sort(key=lambda t: (t[0], t[1]))

    triple_all = rep_sites[3]
    dual_plus_all = sorted(rep_sites[2] + rep_sites[3], key=lambda t: (t[0], t[1]))

    # Validate 41-bp ACGT windows for triple and dual+
    def filter_valid(records):
        valid = []
        for pos1, st, r1, r2, r3 in records:
            w = extract_oriented_window(seq_ref, pos1, st)
            if w is not None:
                valid.append((pos1, st, r1, r2, r3, w))
        return valid

    triple_valid = filter_valid(triple_all)
    dual_plus_valid = filter_valid(dual_plus_all)

    # Summarize chromosome-wide contexts for dual+ and triple
    def summarize_records(records):
        ctx = Counter()
        n_g4 = 0
        n_gt_rep = 0
        n_lc = 0
        gc_sum = 0.0
        for pos1, st, r1, r2, r3, w in records:
            ctx[classify_gg_context(w)] += 1
            if g4_mask_chrom[pos1 - 1]:
                n_g4 += 1
            if is_gt_repeat(w):
                n_gt_rep += 1
            if is_low_complexity(w):
                n_lc += 1
            gc_sum += (w.count("G") + w.count("C")) / WIN_LEN
        n = len(records)
        return {
            "n_valid": n,
            "n_g4": n_g4,
            "n_gt_repeat": n_gt_rep,
            "n_low_complexity": n_lc,
            "mean_gc": (gc_sum / n) if n else 0.0,
            "isoG": ctx["isoG"],
            "5pGG": ctx["5pGG"],
            "3pGG": ctx["3pGG"],
            "midGGG": ctx["midGGG"],
        }

    dual_ctx = summarize_records(dual_plus_valid)
    trip_ctx = summarize_records(triple_valid)

    # Identify all 5 kb bins containing any dual+ valid site
    needed_bins = sorted({(pos1 - 1) // BIN_SIZE for pos1, *_ in dual_plus_valid})

    # Pre-index all unhit eligible G/C candidate controls inside each needed 5 kb bin
    # Keyed by bin_id -> list of (pos1, strand, seq41, k3, k5, gc_cnt, gt_cnt)
    bin_candidates: dict[int, list[tuple[int, str, str, str, str, int, int]]] = {}
    bg_ctx = Counter()
    bg_n_g4 = 0
    bg_n_gt_rep = 0
    bg_n_lc = 0
    bg_gc_sum = 0.0
    bg_n_sampled = 0

    # Group dual_plus_valid by bin so we sample 1 unhit BG site per dual+ site in the same 5kb bin
    dual_by_bin: dict[int, int] = Counter((pos1 - 1) // BIN_SIZE for pos1, *_ in dual_plus_valid)

    for b_id in needed_bins:
        b_start0 = max(WIN_HALF, b_id * BIN_SIZE)
        b_end0 = min(n_len - WIN_HALF, (b_id + 1) * BIN_SIZE)
        cands = []
        for idx0 in range(b_start0, b_end0):
            base = seq_ref[idx0]
            if base == "G":
                st = "+"
            elif base == "C":
                st = "-"
            else:
                continue
            pos1 = idx0 + 1
            if (pos1, st) in hit_positions_set:
                continue
            w = seq_ref[idx0 - WIN_HALF : idx0 + WIN_HALF + 1]
            if "N" in w:
                continue
            if st == "-":
                w = revcomp(w)
            if not set(w).issubset(VALID_ACGT):
                continue
            k3 = w[WIN_HALF - 1 : WIN_HALF + 2]
            k5 = w[WIN_HALF - 2 : WIN_HALF + 3]
            gc_cnt = w.count("G") + w.count("C")
            gt_cnt = w.count("G") + w.count("T")
            cands.append((pos1, st, w, k3, k5, gc_cnt, gt_cnt))
        bin_candidates[b_id] = cands

        # Sample equal-count unhit same-5kb background for chromosome-wide context comparison
        n_need = dual_by_bin[b_id]
        if cands and n_need > 0:
            take = min(n_need, len(cands))
            idxs = rng.choice(len(cands), size=take, replace=False)
            for ci in idxs:
                pos1_b, st_b, w_b, _, _, gc_b, _ = cands[int(ci)]
                bg_ctx[classify_gg_context(w_b)] += 1
                if g4_mask_chrom[pos1_b - 1]:
                    bg_n_g4 += 1
                if is_gt_repeat(w_b):
                    bg_n_gt_rep += 1
                if is_low_complexity(w_b):
                    bg_n_lc += 1
                bg_gc_sum += gc_b / WIN_LEN
                bg_n_sampled += 1

    bg_summary = {
        "n_valid": bg_n_sampled,
        "n_g4": bg_n_g4,
        "n_gt_repeat": bg_n_gt_rep,
        "n_low_complexity": bg_n_lc,
        "mean_gc": (bg_gc_sum / bg_n_sampled) if bg_n_sampled else 0.0,
        "isoG": bg_ctx["isoG"],
        "5pGG": bg_ctx["5pGG"],
        "3pGG": bg_ctx["3pGG"],
        "midGGG": bg_ctx["midGGG"],
    }

    # Build indexed lookup maps per bin for fast matching
    bin_idx_3mer: dict[int, dict[str, list[int]]] = {}
    bin_idx_3mer_gc: dict[int, dict[tuple[str, int], list[int]]] = {}
    bin_idx_5mer: dict[int, dict[str, list[int]]] = {}
    bin_idx_3mer_gc_gt: dict[int, dict[tuple[str, int, int], list[int]]] = {}

    for b_id, cands in bin_candidates.items():
        d3: dict[str, list[int]] = defaultdict(list)
        d3gc: dict[tuple[str, int], list[int]] = defaultdict(list)
        d5: dict[str, list[int]] = defaultdict(list)
        d3gcgt: dict[tuple[str, int, int], list[int]] = defaultdict(list)
        for ci, (_, _, _, k3, k5, gc_cnt, gt_cnt) in enumerate(cands):
            d3[k3].append(ci)
            d3gc[(k3, gc_cnt)].append(ci)
            d5[k5].append(ci)
            d3gcgt[(k3, gc_cnt, gt_cnt)].append(ci)
        bin_idx_3mer[b_id] = d3
        bin_idx_3mer_gc[b_id] = d3gc
        bin_idx_5mer[b_id] = d5
        bin_idx_3mer_gc_gt[b_id] = d3gcgt

    # Deterministic uniform sample of <= MAX_DUAL_SAMPLE cases for >=2/3 cohort
    if len(dual_plus_valid) > MAX_DUAL_SAMPLE:
        chosen_idx = np.sort(rng.choice(len(dual_plus_valid), size=MAX_DUAL_SAMPLE, replace=False))
        dual_sampled = [dual_plus_valid[int(i)] for i in chosen_idx]
    else:
        dual_sampled = list(dual_plus_valid)

    def build_matched_cohort(
        cases_in: list[tuple[int, str, int, int, int, str]],
        mode: str,
        max_ctrls: int,
    ) -> tuple[dict[str, np.ndarray], dict]:
        out_cases: list[bytes] = []
        out_ctrls: list[bytes] = []
        out_off: list[int] = [0]
        out_pos: list[int] = []
        out_strand: list[int] = []       # +1 for '+', -1 for '-'
        out_ctrl_pos: list[int] = []
        out_ctrl_strand: list[int] = []
        out_reads_r1: list[int] = []
        out_reads_r2: list[int] = []
        out_reads_r3: list[int] = []
        out_is_gt: list[bool] = []
        out_is_lc: list[bool] = []
        out_is_g4: list[bool] = []

        n_no_match = 0
        for pos1, st, r1, r2, r3, w in cases_in:
            b_id = (pos1 - 1) // BIN_SIZE
            cands = bin_candidates.get(b_id, [])
            if not cands:
                n_no_match += 1
                continue
            k3 = w[WIN_HALF - 1 : WIN_HALF + 2]
            k5 = w[WIN_HALF - 2 : WIN_HALF + 3]
            gc_cnt = w.count("G") + w.count("C")
            gt_cnt = w.count("G") + w.count("T")

            if mode == "3mer":
                pool = bin_idx_3mer[b_id].get(k3, [])
            elif mode == "3mer_gc":
                pool = bin_idx_3mer_gc[b_id].get((k3, gc_cnt), [])
            elif mode == "5mer":
                pool = bin_idx_5mer[b_id].get(k5, [])
            elif mode == "3mer_gc_gt":
                pool = bin_idx_3mer_gc_gt[b_id].get((k3, gc_cnt, gt_cnt), [])
            else:
                raise ValueError(mode)

            if not pool:
                n_no_match += 1
                continue

            if len(pool) > max_ctrls:
                sel = rng.choice(pool, size=max_ctrls, replace=False)
            else:
                sel = pool

            out_cases.append(w.encode("ascii"))
            out_pos.append(pos1)
            out_strand.append(1 if st == "+" else -1)
            out_reads_r1.append(r1)
            out_reads_r2.append(r2)
            out_reads_r3.append(r3)
            out_is_gt.append(is_gt_repeat(w))
            out_is_lc.append(is_low_complexity(w))
            out_is_g4.append(bool(g4_mask_chrom[pos1 - 1]))

            for ci in sel:
                c_pos1, c_st, c_w, *_ = cands[int(ci)]
                out_ctrls.append(c_w.encode("ascii"))
                out_ctrl_pos.append(c_pos1)
                out_ctrl_strand.append(1 if c_st == "+" else -1)
            out_off.append(len(out_ctrls))

        arrays = {
            "cases": np.array(out_cases, dtype="S41"),
            "ctrls": np.array(out_ctrls, dtype="S41"),
            "off": np.array(out_off, dtype=np.int32),
            "pos": np.array(out_pos, dtype=np.int32),
            "strand": np.array(out_strand, dtype=np.int8),
            "ctrl_pos": np.array(out_ctrl_pos, dtype=np.int32),
            "ctrl_strand": np.array(out_ctrl_strand, dtype=np.int8),
            "reads_r1": np.array(out_reads_r1, dtype=np.int32),
            "reads_r2": np.array(out_reads_r2, dtype=np.int32),
            "reads_r3": np.array(out_reads_r3, dtype=np.int32),
            "is_gt_repeat": np.array(out_is_gt, dtype=bool),
            "is_low_complexity": np.array(out_is_lc, dtype=bool),
            "is_g4": np.array(out_is_g4, dtype=bool),
        }
        stats = {
            "candidate_cases": len(cases_in),
            "retained_cases": len(out_cases),
            "excluded_no_same5kb_match": n_no_match,
            "total_controls": len(out_ctrls),
            "max_controls_per_case": max_ctrls,
            "n_gt_repeat_cases": int(np.sum(arrays["is_gt_repeat"])),
            "n_low_complexity_cases": int(np.sum(arrays["is_low_complexity"])),
            "n_non_repetitive_cases": int(np.sum(~arrays["is_low_complexity"])),
            "n_unique_5kb_bins": len(set(int(p - 1) // BIN_SIZE for p in out_pos)),
        }
        return arrays, stats

    cohort_specs = [
        ("t3", triple_valid, "3mer", 5),
        ("t3gc", triple_valid, "3mer_gc", 5),
        ("d3gc", dual_sampled, "3mer_gc", 3),
        ("t5", triple_valid, "5mer", 5),
        ("t3gcgt", triple_valid, "3mer_gc_gt", 5),
    ]

    out_arrays: dict[str, np.ndarray] = {}
    cohort_stats: dict[str, dict] = {}
    for pfx, c_list, mode, cap in cohort_specs:
        arrs, st = build_matched_cohort(c_list, mode, cap)
        for k, v in arrs.items():
            out_arrays[f"{pfx}_{k}"] = v
        cohort_stats[pfx] = st

    # Check exact overlap between d3gc and t3gc
    t3_set = set(zip(out_arrays["t3_pos"].tolist(), out_arrays["t3_strand"].tolist()))
    d3_set = set(zip(out_arrays["d3gc_pos"].tolist(), out_arrays["d3gc_strand"].tolist()))
    cohort_stats["d3gc"]["overlap_with_t3_cases"] = len(t3_set & d3_set)
    cohort_stats["d3gc"]["sampling_rule"] = (
        f"Deterministic uniform random sample of {MAX_DUAL_SAMPLE} out of {len(dual_plus_valid)} valid >=2/3 sites "
        f"(seed={SEED}; expected triple overlap = {MAX_DUAL_SAMPLE * len(triple_valid) / max(1, len(dual_plus_valid)):.1f})"
    )

    meta = {
        "chromosome": chrom,
        "reference": f"GRCh38 {chrom} ({n_len:,} bp)",
        "accession": "GSE272366",
        "citation": "Takhaveev et al. (2026) Nature Chemical Biology 22(5):716-727 (DOI: 10.1038/s41589-025-02052-6, PMID: 41174235)",
        "samples": ["GSM8399532_HAP1_OG_R1", "GSM8399533_HAP1_OG_R2", "GSM8399534_HAP1_OG_R3"],
        "coordinate_convention": "1-based GRCh38 inclusive; 41-bp window centered at index 20 oriented with oxidized G on + strand",
        "mapq_min": MAPQ_MIN,
        "seed": SEED,
        "filter_funnel": funnel,
        "total_unique_refG_sites": len(site_counts),
        "rep1_only_sites": len(rep_sites[1]),
        "rep2_only_sites": len(rep_sites[2]),
        "rep3_all_sites": len(rep_sites[3]),
        "dual_plus_sites": len(dual_plus_all),
        "valid_41bp_dual_plus_sites": len(dual_plus_valid),
        "valid_41bp_triple_sites": len(triple_valid),
        "symmetric_g4_bases": int(np.sum(g4_mask_chrom)),
        "context_summary": {
            "dual_plus_2of3": dual_ctx,
            "triple_3of3": trip_ctx,
            "same_5kb_bin_unhit_bg": bg_summary,
        },
        "cohort_stats": cohort_stats,
    }
    return out_arrays, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build reproducible GSE272366 human 8-oxoG-seq .npz benchmarks.")
    parser.add_argument("--raw-dir", type=Path, default=Path("/home/sandbox/workspace/downloads"))
    parser.add_argument(
        "--fasta-dir",
        type=Path,
        default=Path("/home/sandbox/workspace/.scratch/83ca467a-78aa-4cbf-a82b-2151ee285cc9/geo"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/home/sandbox/workspace/polb_oqs_aging_clock/inputs"),
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    chroms = ["chr22", "chr21", "chr20"]
    print("Loading GRCh38 FASTA sequences for:", chroms)
    chrom_seqs = {}
    for ch in chroms:
        fp = args.fasta_dir / f"hg38_{ch}.fa.gz"
        if not fp.exists():
            raise FileNotFoundError(f"Missing FASTA: {fp}")
        chrom_seqs[ch] = load_fasta_gz(fp)
        print(f"  {ch}: {len(chrom_seqs[ch]):,} bp")

    print("Parsing GSM8399532/533/534 replicate TSVs (single pass)...")
    site_counts, funnels = parse_replicates_for_chroms(args.raw_dir, chroms, chrom_seqs)

    # Preserve existing target_loci_mapq30_counts if present in prior chr22 NPZ metadata
    prior_npz = args.out_dir / "gse272366_chr22_benchmark.npz"
    target_loci_counts = None
    if prior_npz.exists():
        try:
            old = np.load(prior_npz, allow_pickle=True)
            old_m = json.loads(str(old["metadata_json"].item()))
            target_loci_counts = old_m.get("target_loci_mapq30_counts")
        except Exception:
            target_loci_counts = None

    # Independent deterministic RNG streams per chromosome so unseen chr21/chr20
    # are strictly independent of chr22 construction
    chrom_seeds = {"chr22": SEED, "chr21": SEED + 21, "chr20": SEED + 20}

    results = {}
    for ch in chroms:
        print(f"\nBuilding benchmark cohorts for {ch} (seed={chrom_seeds[ch]})...")
        rng = np.random.default_rng(chrom_seeds[ch])
        arrs, meta = build_chrom_benchmark(ch, chrom_seqs[ch], site_counts[ch], funnels[ch], rng)
        if ch == "chr22" and target_loci_counts is not None:
            meta["target_loci_mapq30_counts"] = target_loci_counts
        results[ch] = (arrs, meta)
        print(
            f"  {ch}: unique_G={meta['total_unique_refG_sites']:,} "
            f"(rep1={meta['rep1_only_sites']:,}, rep2={meta['rep2_only_sites']:,}, rep3={meta['rep3_all_sites']:,})"
        )
        for pfx, st in meta["cohort_stats"].items():
            print(
                f"    {pfx:6s}: cases={st['retained_cases']:4d} (ctrls={st['total_controls']:5d}, "
                f"5kb_bins={st['n_unique_5kb_bins']:4d}, GT_rep={st['n_gt_repeat_cases']:4d}, "
                f"LC={st['n_low_complexity_cases']:4d}, nonRep={st['n_non_repetitive_cases']:4d})"
            )

    # Save chr22 discovery archive
    arr22, meta22 = results["chr22"]
    out22 = args.out_dir / "gse272366_chr22_benchmark.npz"
    np.savez_compressed(out22, metadata_json=np.array(json.dumps(meta22)), **arr22)
    print(f"\nSaved {out22} ({out22.stat().st_size:,} bytes)")

    # Save frozen external validation archive (chr21 + chr20)
    ext_arrays: dict[str, np.ndarray] = {}
    ext_meta = {
        "accession": "GSE272366",
        "role": "frozen_unseen_external_validation",
        "chromosomes": ["chr21", "chr20"],
        "per_chromosome": {},
    }
    for ch in ("chr21", "chr20"):
        arr_c, meta_c = results[ch]
        ext_meta["per_chromosome"][ch] = meta_c
        for k, v in arr_c.items():
            ext_arrays[f"{ch}_{k}"] = v
    out_ext = args.out_dir / "gse272366_chr21_chr20_unseen_benchmark.npz"
    np.savez_compressed(out_ext, metadata_json=np.array(json.dumps(ext_meta)), **ext_arrays)
    print(f"Saved {out_ext} ({out_ext.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
