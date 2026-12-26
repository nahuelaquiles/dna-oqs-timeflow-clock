# DNA as an Open-Quantum Circuit Recording Internal and Environmental Timeflow Through Mutagenesis

[![Release](https://img.shields.io/badge/release-v3.1.0-blue.svg)](https://github.com/nahuelaquiles/dna-oqs-timeflow-clock/releases/tag/v3.1.0)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA)

Complete, offline-reproducible codebase, 19 SHA-256-verified reference inputs, 24 curated CSV datasets, consolidated 24-sheet Supplementary Data workbook, publication figures, and submission manuscripts for:

> **Nahuel Aquiles Garcia** (2026). *DNA as an open-quantum circuit recording internal and environmental timeflow through mutagenesis.*  
> Correspondence: gecorpinfo@gmail.com | ORCID: [0000-0001-6903-9972](https://orcid.org/0000-0001-6903-9972)

---

## Key Scientific Findings (v3.1.0 / v3.0.0 Audited Core)

1. **Multi-Chromosome Zero-Refit Human 8-oxoG-seq Benchmark (`GSE272366`: `chr22` Discovery + Frozen Unseen `chr21`/`chr20`, 1,738,889 Calls, 78,631 Unique 41-bp Windows):**
   - All analytical equations and numerical solvers in Modules 5–6 and *CRY1* are synchronized to the exact **Glauber KMS transition law** (Eq. S4: $W(n \leftarrow m) = \gamma_{\mathrm{bath}} S_{nm} / [1 + \exp(\beta(E_n - E_m))]$, $T = 310.15\text{ K}$), with `Davies_Metropolis`, `Davies_NoBath`, `Davies_UnifK`, and `FullH_Gibbs` retained as explicit ablations.
   - On the predefined primary endpoint (`3/3` replicates matched within `5 kb` on central 3-mer and exact `41 bp` GC count), zero-refit `Davies_GKSL` replicates across discovery `chr22` (`0.5912`, `5 kb` block-bootstrap 95% CI `[0.5694, 0.6123]`, equal-region-weighted `C_reg = 0.5965`), frozen unseen `chr21` (`0.5899 [0.5684, 0.6121]`), and frozen unseen `chr20` (`0.5895 [0.5631, 0.6151]`; pooled unseen `chr21+chr20` `0.5897 [0.5730, 0.6064]`, `C_reg = 0.5769`), outperforming local `RateNorm` (`0.5515`, $\Delta = +0.0382 [+0.0139, +0.0630]$) and bath-free `Davies_NoBath` (`0.5409`, $\Delta = +0.0488$).
   - **Strict negative and boundary controls:**
     - An exploratory strand `G+T` count (`GT_Strand_Count`) leads overall (`0.7065` `chr22` / `0.6814` pooled unseen) due to heavy `(GT)_n` tandem-repeat enrichment (`0.7691` / `0.8143`), shrinks under equal-5kb-region weighting, and falls below `Davies_GKSL` in `Non_Repetitive` DNA (`0.5481` vs `0.5758` `chr22`; `0.5312` vs `0.5568` pooled unseen). In a rebuilt exact strand `G+T`-matched cohort (`3/3 3-mer+GC+GT`), `Davies_GKSL` retains residual signal (`chr22` `0.5471 [0.5090, 0.5834]`, `C_reg = 0.5717`; pooled unseen `0.5239 [0.5003, 0.5479]`, `C_reg = 0.5326`, though unseen `chr20` alone is `0.5106`).
     - In `Non_Repetitive` DNA, classical detailed-balance nearest-neighbor hopping (`ClassHop_NN`) matches or exceeds `Davies_GKSL` (`0.5994` vs `0.5758` on `chr22`; `0.5737` vs `0.5568` pooled unseen).
     - In overlap-free `1 Mb` block 5-fold CV (`chr22`) and frozen cross-chromosome transfer (`chr22 -> chr21+chr20`, excluding pairs within $\pm 40\text{ bp}$ or sharing exact windows), adding `log(Davies_GKSL)` to a 164-parameter positional logistic model produces negligible incremental accuracy (`+0.0030` CV; `+0.0032` transfer on primary `3/3 3-mer+GC`).
   - Exact Green's-function source-to-trap migration distance on `chr22 3/3 3-mer+GC` is `5.81 bp` across all windows (`p90 = 12.49 bp`) and `3.52 bp` in non-repetitive DNA (`p90 = 7.79 bp`).
   - G4 sequence-motif depletion is consistent across all three chromosomes (pooled `>=2/3` `OR = 0.377`, Fisher $p = 1.03 \times 10^{-38}$; `3/3` `OR = 0.113`, $p = 1.42 \times 10^{-10}$), whereas `5'-GG` over `3'-GG` polarity is chromosome-heterogeneous (absent on `chr21 >=2/3` `OR = 1.061, p = 0.122`; reversed on `chr21 3/3` `OR = 0.438, p = 5.46e-9`; null on pooled `3/3` `OR = 0.915, p = 0.220`).
   - In the *E. coli* B REL606 LTEE (`30,877` PASS SNPs sampled to `63,000` generations, `100.00%` reference match), local `RateNorm` (`AUROC = 0.6666`) beats Glauber `Davies_GKSL` (`0.5550`) on focal neutral `G:C -> T:A` (`n = 398`).
2. **Sub-Picosecond Decoherence, Exact Choi PPT Bounds & Encounter-vs-Renewal POLB Kinetics:**
   - At `310.15 K`, aqueous dephasing reduces coherence by 3x in `0.11 ps` and yields exact Choi positive-partial-transpose (PPT) separability lower bounds of `1.250–2.486 ps` (Hanson et al., 2020), eight orders of magnitude faster than POLB `G:T` tautomer sojourns (`0.325 ms`)—excluding warm coherence in living DNA.
   - Exact absorbing-chain CTMC kinetics (`D = (o+w)(r+c)+fc`) explicitly separate wrong-incorporation probability per fresh dNTP encounter (`q = 0.75`: `4.170 sSNVs/yr`, `28.8%` of empirical `14.5/yr` neuronal SBS5) from completed-repair renewal (`P_renewal = e / [e + (1-q)s]`: `16.661 sSNVs/yr` at `s = 1.00`; `1.390–18.510 sSNVs/yr` at `q = 0.25`), while demonstrating that the viscogen-controlled `H2O/D2O` fidelity KIE (`1.006x / 1.134x / 1.630x`; `1.1320x–1.1336x` across all renewal denominators) is virtually invariant to the event denominator and testable in cell-free purified POLB assays without whole-organism `D2O` confounding.
3. **Environmental Sensitivity Boundaries & Benchtop Falsification Roadmap:**
   - Factorial decomposition shows `92.64%` of modeled age-90 BER escalation (`1.276x`) arises from `-28%` editing-capacity loss (`1.256x`) versus `5.30%` from circadian amplitude/phase drift (`1.015x`).
   - Exact 12D `14N` CISS–Haberkorn–GKSL simulations show oriented `75 deg` polarity reversal (`-6.82 pp`) vanishes identically under 3D isotropic averaging (`-2.78e-15 pp`, hypomagnetic shift attenuated `114x` to `-0.0346 pp`), requiring Mu-metal/tri-axis Helmholtz shielding (not Faraday cages) paired with direct molecular lesion/mutation readouts.
   - Absorbed-dose space-radiation modeling (MSL/RAD Mars cruise `0.481 mGy/d`, `1.840 mSv/d`) yields `1-yr` ISS (`+0.94%–1.03%`) and `1,000-d` Mars (`+4.53%–5.13%`) whole-life budgets, with separate `ID8` indel tracks.

---

## One-Command Clean-Room Reproduction

Tested on **Python 3.12.16**, **NumPy 2.3.5**, **SciPy 1.18.1**, **pandas 2.3.3**, **Matplotlib 3.11.2**, **scikit-learn 1.9.1**, and **openpyxl 3.1.5** (`requirements.txt`).

```bash
# 1. Install locked dependencies
pip install -r requirements.txt

# 2. Reproduce ALL 24 CSV tables, 8 figure pairs (PNG+SVG), and 22/22 internal checks into a clean directory
POLB_OUT_DIR=/tmp/clean_v3 bash reproduce_all.sh

# 3. Verify all 19 SHA-256 input hashes, 22/22 internal certification checks, and strict
#    numerical agreement (rtol=1e-9, atol=1e-10, exact NaN/inf masks) across all 24 archived CSVs
python3 scripts/verify_reproducibility.py --root . --out-dir /tmp/clean_v3 --compare-dir .
```

Or using GNU Make:

```bash
make all        # Regenerate data, CRY1, Module 6 GSE272366, figures, and verify
make verify     # Run deterministic & SHA-256 verifier
```

---

## Repository Structure

```text
dna-oqs-timeflow-clock/
├── inputs/                     # 19 SHA-256-verified offline reference inputs + manifest.json
│   ├── gse272366_chr22_benchmark.npz             # Discovery HAP1 chr22 Click-code-seq archive (66 arrays)
│   └── gse272366_chr21_chr20_unseen_benchmark.npz # Frozen unseen chr21 + chr20 archive (131 arrays)
├── scripts/
│   ├── build_gse272366_benchmark.py              # Deterministic raw-to-window GSE272366 preprocessor
│   ├── run_polb_oqs_aging_pipeline.py            # Modules 1–4 (Davies-GKSL, Choi PPT, POLB encounter/renewal, CISS, dose)
│   ├── run_dna_circuit_and_ltee_module5.py       # Module 5 (Glauber Eq. S4 DNA circuits, ablation, LTEE 5-model & 61-bp)
│   ├── run_human_8oxog_benchmark.py              # Module 6 (GSE272366 3-chr, 12 models, 5 cohorts, 6 strata, 1 Mb CV & transfer)
│   ├── generate_figures.py                       # Main Figs 1–6 + SI Fig S1 (PNG + SVG pairs)
│   └── verify_reproducibility.py                 # 19 SHA-256 hashes + 22/22 checks + 24-CSV strict comparator
├── cry1_validation/            # Independent zero-refit human CRY1 Glauber Eq. S4 validation & Fig S2
├── data/                       # 21 curated CSVs + polb_oqs_master_summary.json (22/22 PASS)
├── figures/                    # All 8 publication figure pairs (16 files: PNG + SVG)
├── manuscript/
│   ├── main_manuscript.tex / .pdf                # Main manuscript (26 pp, Nature Communications format)
│   ├── supplementary_information.tex / .pdf      # Supplementary Methods, Notes S1–S6, Tables S1–S9, Figs S1–S2 (16 pp)
│   ├── cover_letter_natcomm.tex / .pdf           # Submission cover letter (3 pp)
│   ├── references.bib                            # Verified BibTeX bibliography
│   └── supplementary_data/                       # Supplementary_Data_1..24.csv + Supplementary_Data_All_Tables.xlsx
├── Makefile
├── reproduce_all.sh
├── requirements.txt
├── CITATION.cff
├── LICENSE (MIT)
└── LICENSE-DATA (CC-BY-4.0)
```

---

## Changelog

- **`v3.1.0` (2026-12-26):** Restored the unifying conceptual framing of genomic DNA as a thermally equilibrated open-quantum circuit and irreversible thermodynamic timeflow recorder (Title, Abstract, Introduction, Discussion, Supplementary Information, and Cover Letter) while keeping 100% of the audited `v3.0.0` Glauber KMS codebase, multi-chromosome `GSE272366` benchmarks, strict negative/boundary controls, 24 CSV tables, 8 figure pairs, and 22/22 clean-room checks byte-for-byte unchanged.
- **`v3.0.0` (2026-12-26):** Synchronized all Modules 5–6 and *CRY1* analytical equations and solvers to exact Glauber KMS Eq. S4 (retaining Metropolis, NoBath, UnifK, and FullH_Gibbs as ablations); added deterministic `GSE272366` raw-to-window preprocessor (`build_gse272366_benchmark.py`) and frozen unseen external validation on GRCh38 `chr21` and `chr20` (`1,738,889` calls, `78,631` unique windows, 12 models, 5 cohorts including rebuilt exact `G+T`, 5 kb block bootstrap, equal-region weighting, 6 repeat/density strata, overlap-free 1 Mb block CV & cross-chromosome transfer, and exact Green's-function migration length); resolved POLB encounter-vs-completed-repair renewal denominator (`m2_polb_encounter_vs_renewal_sensitivity.csv`); locked `requirements.txt` and explicit numerical tie tolerance achieving `24/24` strict clean-room CSV reproduction (`22/22` internal checks, `19/19` input hashes); added 24-sheet Excel workbook (`2,157` CSV data rows, explicit `"inf"` strings, zero formulas); and updated Discussion with experimental roadmap controls (cell-free POLB vs whole-organism `D2O`, Mu-metal/Helmholtz vs Faraday shielding, and LNGS underground radiation context).
- **`v2.0.0` (2026-12-26):** Added `chr22` `GSE272366` benchmark, Choi PPT bounds, absorbing-chain POLB CTMC, 3D isotropic CISS averaging, absorbed-dose Mars/ISS budgets, and strand-symmetric KMS DNA circuits (`21/21` checks, `21` CSVs).
- **`v1.0.0` (2026-12-26):** Initial public release (`19/19` checks, `16` CSVs, `7` figure pairs).

## Citation & License

- Software and analysis scripts: **MIT License** (`LICENSE`).
- Curated datasets, figures, and documentation: **CC-BY-4.0** (`LICENSE-DATA`).
- See `CITATION.cff` for citation metadata.
