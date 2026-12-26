# Open-Quantum Kinetics and Thermal Hole Transport Predict Human DNA Oxidation Hotspots and Mutagenesis

[![Release](https://img.shields.io/badge/release-v2.0.0-blue.svg)](https://github.com/nahuelaquiles/dna-oqs-timeflow-clock/releases/tag/v2.0.0)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA)

Complete, offline-reproducible codebase, SHA-256-verified reference inputs, curated datasets, consolidated 21-sheet Supplementary Data workbook, publication figures, and submission manuscripts for:

> **Nahuel Aquiles Garcia** (2026). *Open-quantum kinetics and thermal hole transport predict human DNA oxidation hotspots and mutagenesis.*  
> Correspondence: gecorpinfo@gmail.com | ORCID: [0000-0001-6903-9972](https://orcid.org/0000-0001-6903-9972)

---

## Key Scientific Findings (v2.0.0)

1. **Zero-Refit Human Genomics Discrimination (`GSE272366` 8-oxoG-seq, GRCh38 `chr22`, 525,796 calls):**
   - Without refitting a single physical parameter, exact eigenbasis Kubo–Martin–Schwinger (KMS) Davies–GKSL thermal hole transport (`Davies_GKSL`) discriminates reproducible endogenous single-nucleotide 8-oxoG hotspots across four strictly matched case–control cohorts (`3/3` replicates exact 3-mer + same 5-kb bin: concordance `0.6401`; exact 3-mer + exact 41-bp GC: `0.5884`; `>=2/3` replicates exact 3-mer + exact GC: `0.5564`; `3/3` replicates exact 5-mer: `0.5969`), outperforming zero-transport local trapping (`RateNorm`), infinite-range equilibrium (`Boltzmann_Eq`), classical hopping (`ClassHop_NN`, `ClassHop_SE`), flanking A:T (`Flank_NoGG`), and v1.0 high-temperature `Legacy_HakenStrobl_v1`.
   - Replicates strong directional `5'-GG` over `3'-GG` oxidation polarity (`OR = 1.726`, Fisher `p = 1.69e-60`) and cellular G4 motif oxidation depletion (`OR = 0.369`, `p = 8.02e-17` in `>=2/3`; `OR = 0.122`, `p = 4.34e-05` in `3/3`; An et al., *NAR* 2021).
   - Contrasts cleanly with evolutionary mutation fixation in the 60,000-generation *E. coli* B REL606 LTEE (`30,877` PASS SNPs, `100.00%` reference match), where local `RateNorm` (`AUROC = 0.6666`) beats `Davies_GKSL` (`0.5574`), demonstrating a direct lesion-formation versus repair/fixation dissociation.
2. **Sub-Picosecond Decoherence, Exact Choi PPT Bounds & Absorbing-Chain POLB Kinetics:**
   - At `310.15 K`, aqueous dephasing reduces coherence by 3x in `0.11 ps` and yields exact Choi positive-partial-transpose (PPT) separability lower bounds of `1.250–2.486 ps` (Hanson et al., 2019), eight orders of magnitude faster than POLB `G:T` tautomer sojourns (`0.325 ms`)—ruling out long-lived warm coherence.
   - Exact absorbing-chain CTMC kinetics (`D = (o+w)(r+c)+fc`, `q = 0.75`) quantify how active-site competition attenuates a `3.53x` microscopic proton-transfer KIE to `1.006x`, `1.134x`, and `1.630x`, show how iso-viscous `H2O` viscogen controls remove the `1.23x` `D2O` viscosity confounder, and bound POLB/BER strictly as a nested partial rate-budget magnitude (`15.7%–28.8%` of empirical neuronal SBS5 `14.5/yr`; `26.1%` of `16.0/yr` total) complementary to broad collateral mutagenesis (Spisak et al., *Nature* 2026).
3. **Environmental Sensitivity Boundaries & Benchtop Falsification:**
   - Factorial decomposition shows `92.64%` of modeled age-90 BER escalation (`1.276x`) arises from `-28%` editing-capacity loss (`1.256x`) versus `5.30%` from circadian amplitude/phase drift (`1.015x`).
   - Exact 12D `14N` CISS–Haberkorn–GKSL simulations show oriented `75 deg` polarity reversal (`-6.82 pp`) vanishes identically under 3D isotropic orientation averaging (`2.78e-15 pp`, hypomagnetic shift attenuated `114x` to `-0.0346 pp`).
   - Space-radiation sSNVs and separate `ID8` indels are derived directly from absorbed doses (MSL/RAD Mars cruise `0.481 mGy/d`, `1.840 mSv/d`), yielding realistic whole-life mission budgets (`1-yr` ISS `+0.94%–1.04%`, `1,000-d` Mars `+4.53%–5.13%`).
   - Assay-adjusted duplex-sequencing power (`90%` power, `alpha = 0.01`, `f_call = 0.70`, error floor `1e-8`, `1.5x` overdispersion) identifies cell-free POLB `H2O/D2O` + viscogen assays (`0.00085–0.0142 Gb`/arm) and targeted *MYC* WT vs. `G29T` Click-code-seq as immediate benchtop tests.

---

## One-Command Clean-Room Reproduction

Tested on **Python 3.12.16**, **NumPy 2.3.5** (`>=2.0` required for `np.trapezoid`), **SciPy 1.18.1**, **pandas 2.3.3**, and **Matplotlib 3.11.2**.

```bash
# 1. Install pinned/tested dependencies
pip install -r requirements.txt

# 2. Reproduce ALL 21 CSV tables, 8 figure pairs (PNG+SVG), and 21/21 checks into a clean directory
POLB_OUT_DIR=/tmp/polb_cleanroom bash reproduce_all.sh

# 3. Verify all 18 SHA-256 input hashes, 21/21 physics/empirical checks, and scale-aware numerical
#    agreement (rtol=1e-9, atol=1e-10, exact NaN/inf mask checks) against archived v2.0.0 outputs
python3 scripts/verify_reproducibility.py --root . --out-dir /tmp/polb_cleanroom --compare-dir .
```

Or using GNU Make:

```bash
make all        # Regenerate data, CRY1, Module 6 GSE272366, figures, and verify
make verify     # Run deterministic & SHA-256 verifier
```

> **Floating-point note:** Cross-platform BLAS/LAPACK implementations may introduce sub-`1e-11` floating-point differences rather than byte-identical CSV hashes; `scripts/verify_reproducibility.py --compare-dir` therefore validates exact text columns, exact `NaN`/`±inf` masks, and finite numerical values via `math.isclose(rel_tol=1e-9, abs_tol=1e-10)`.

---

## Repository Structure

```text
dna-oqs-timeflow-clock/
├── inputs/                     # 18 SHA-256-verified offline reference inputs + manifest.json
│   └── gse272366_chr22_benchmark.npz  # Human HAP1 chr22 Click-code-seq (GSE272366) offline archive
├── scripts/
│   ├── run_polb_oqs_aging_pipeline.py       # Modules 1–4 (Davies-GKSL, Choi PPT, POLB CTMC, CISS, dose)
│   ├── run_dna_circuit_and_ltee_module5.py  # Module 5 (KMS DNA circuits, ablation, LTEE 5-model & 61-bp)
│   ├── run_human_8oxog_benchmark.py         # Module 6 (GSE272366 chr22 context + 8-model discrimination)
│   ├── generate_figures.py                  # All 8 publication figure pairs (Main Figs 1–6 + SI Figs S1–S2)
│   └── verify_reproducibility.py            # SHA-256 + 21/21 check + scale-aware clean-room comparator
├── cry1_validation/            # Independent zero-refit human CRY1 exact eigenbasis KMS validation
├── data/                       # 18 curated CSVs + polb_oqs_master_summary.json (21/21 PASS)
├── figures/                    # All 8 publication figures (PNG + SVG pairs)
├── manuscript/
│   ├── main_manuscript.tex / .pdf           # Main manuscript (22 pp, Nature Communications format)
│   ├── supplementary_information.tex / .pdf # Supplementary Methods, Notes S1–S6, Tables S1–S9, Figs S1–S2
│   ├── cover_letter_natcomm.tex / .pdf / .md
│   ├── pre_submission_audit_report.md       # Full v2.0.0 audit & editorial point-by-point resolution
│   ├── references.bib                       # Verified BibTeX bibliography
│   └── supplementary_data/                  # Supplementary_Data_1..21.csv + Supplementary_Data_All_Tables.xlsx
├── Makefile
├── reproduce_all.sh
├── requirements.txt
├── CITATION.cff
├── LICENSE (MIT)
└── LICENSE-DATA (CC-BY-4.0)
```

---

## Changelog

- **`v2.0.0` (2026-12-26):** Complete scientific and reproducibility upgrade resolving all Critical and Major items from independent editorial review—exact Choi PPT separability bounds (`1.25–2.49 ps`), absorbing-chain POLB CTMC with `D2O` viscogen controls, factorial circadian capacity decomposition (`92.64%`), 3D isotropic CISS orientation averaging, absorbed-dose radiobiology with MSL/RAD Mars `0.481 mGy/d` and finite mission budgets, strand-symmetric exact eigenbasis KMS Davies–GKSL DNA circuits, unified `61-bp` LTEE `318`-pair & 5-model comparison, and **Module 6 zero-refit human HAP1 `chr22` 8-oxoG-seq (`GSE272366`) discrimination** (`21/21` checks PASS).
- **`v1.0.0` (2026-12-26):** Initial public release (`19/19` checks, `16` CSVs, `7` figure pairs). Preserved in git tag history.

## Citation & License

- Software and analysis scripts: **MIT License** (`LICENSE`).
- Curated datasets, figures, and documentation: **CC-BY-4.0** (`LICENSE-DATA`).
- See `CITATION.cff` for citation metadata.
