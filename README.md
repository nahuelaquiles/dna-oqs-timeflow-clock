# Open-Quantum DNA Circuits Transduce Thermodynamic, Planetary, and Cosmic Time into Somatic Mutations

[![License: MIT (Code)](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![License: CC BY 4.0 (Data & Figures)](https://img.shields.io/badge/Data%20%26%20Figures-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA)
[![Reproducibility](https://img.shields.io/badge/Reproducibility-Deterministic%20%7C%2019%2F19%20Checks%20PASS-brightgreen.svg)](scripts/verify_reproducibility.py)

**Sole Author:** Nahuel Aquiles Garcia ([ORCID: 0000-0001-6903-9972](https://orcid.org/0000-0001-6903-9972))  
GECORP, San Miguel del Monte, Buenos Aires, Argentina · Department of Clinical Biochemistry, Aalborg University Hospital, Aalborg, Denmark  
Contact: `gecorpinfo@gmail.com`

---

## Plain-Language Overview

Even in human cortical neurons that never divide again after birth, genomic DNA accumulates clock-like somatic single-nucleotide variants (mutational signature **SBS5**) linearly across an entire human lifespan (~14.8 mutations per neuron per year). In this study, I ask a foundational physical question: **how does genomic DNA physically sense, transduce, and record the forward arrow of chronological time across microscopic, planetary, and cosmic scales—without invoking fragile, unphysical warm quantum coherence?**

I formulate and computationally audit a **magic-free, three-tier open-quantum-system (OQS) framework** embedded inside sequence-resolved human DNA circuits:

1. **Tier 1 — Universal Thermodynamic Arrow (invariant from deep ocean to Mars):** Aqueous thermal noise collapses proton superpositions in **~0.11 ps**, forcing quantum retrodiction (Petz recovery) into classical Bayes updating (`RoM = 1.0000`). Even in this strictly classical stationary regime, asymmetric Eckart proton tunneling and harmonic zero-point energy enhance rare-tautomer formation inside the DNA polymerase $\beta$ (`POLB`) base-excision repair pocket by **3.53$\times$**. ATP/dNTP-driven nick sealing pays **80.97$\times$ the Landauer bit-erasure cost**, latching transient proton shifts into permanent double-stranded ticks that account for a **partial 15.7%–28.8% share** of neuronal SBS5 (`12.8%–63.8%` sensitivity corridor; neuronal trajectory $R^2 = 0.99991$).
2. **Tier 2 — Planetary Astrodynamic & Geomagnetic Pacing (with quantitative exclusions):** Earth's 24.0 h rotation gates DNA repair via circadian feedback (`1.000×` aligned `< 1.020×` flat `< 1.131×` antiphase), while an exact 12-dimensional $^{14}\mathrm{N}$ chiral-induced spin selectivity (CISS)–Haberkorn–GKSL solver shows that Earth's $50\,\mu\mathrm{T}$ geomagnetic field modulates chromatin-tethered, microsecond-coherent chiral radical pairs (**$-6.82$ pct pts** on polarity flip; **$-3.95$ pct pts** under hypomagnetic shielding) while rigorously excluding quiet $50\,\mathrm{nT}$ diurnal ripples (`0.0043 pct pts`), fast-relaxing free radicals (`1.71e-13 pct pts`), achiral controls (`1.25e-14 pct pts`), and closed-shell duplex B-DNA Zeeman splitting (`4.02e-55 pct pts`).
3. **Tier 3 — Cosmic-Ray Gradient & Sequence-Resolved DNA Circuits:** Across five environments from 4,000 m ocean depth to Mars 1,000-day transit, cosmic-ray `ID8` damage climbs monotonically (**0.08% $\to$ 74.40%**) atop the invariant Tier 1 baseline while solar neutrino CEvNS (`1.42e-14/yr`) and ISS orbital relativity at 408 km (`|dtau/tau| = 2.85e-10`) are excluded by $>9$ orders of magnitude. Embedding Tiers 1–3 inside a 60 bp tight-binding GKSL $\pi$-stack charge-transport circuit across authentic NCBI RefSeq human promoters (*MYC*, *KRAS*, *TP53*, AT-rich control) and an out-of-sample zero-refit circadian pacemaker gene (*CRY1*) demonstrates how external-signal ablation (`S0`–`S7`) directly steers 90-year localized mutagenesis (`+17.92%` Full Earth, `+71.30%` ISS LEO, `+264.83%` Mars GCR in *MYC*) and enables single-base "circuit-breaker" mutations to non-locally rewire distal 5–30 bp oxidative traps (`+13.94%` to `+17.78%` in *MYC* `G29T`; `+81.86%` to `+85.74%` in *CRY1* proximal promoter `C20A` vs. fault-tolerant buffering in its distal super-G4 `C16A`).
4. **Independent Empirical Validation & Powered Benchtop Falsification:** Strictly bounded to duplex $\pi$-stack hole-trapping physics (without extrapolating bacterial replication to human neurons), an audit of **30,877 PASS SNPs** from the 60,000-generation *Escherichia coli* B REL606 LTEE confirms a four-way double dissociation: neutral direct-duplex oxidation (`G:C -> T:A`) is strongly enriched (**1.245$\times$**, `AUROC = 0.652`, $p = 8.26\times 10^{-19}$; `1.148×` vs. dinucleotide shuffles, $p = 3.67\times 10^{-8}$), whereas MMR-null replicative transitions are depleted (`0.930×`) and cytosolic-pool *mutT* transversions drop `14,380×` and vanish under shuffling ($p = 0.508$). A 90%-power ($\alpha = 0.01$) experimental roadmap identifies immediately feasible benchtop assays (cell-free `POLB` $\mathrm{H_2O}$/$\mathrm{D_2O}$ duplex sequencing at `0.00040–0.00663 Gb/arm`, *MYC* `G29T` Click-code-seq, and chiral G4 magnetic chambers).

---

## Repository Map

```text
dna-oqs-timeflow-clock/
├── README.md                        # Overview, findings, and one-command reproduction guide
├── LICENSE                          # MIT License (all software and scripts)
├── LICENSE-DATA                     # CC-BY-4.0 License (datasets, figures, and documentation)
├── CITATION.cff                     # Machine-readable citation metadata
├── requirements.txt                 # Pinned Python dependencies
├── Makefile                         # Deterministic GNU Make pipeline (acyclic DAG audited)
├── reproduce_all.sh                 # One-command clean-room full reproduction runner
├── inputs/                          # Bundled offline NCBI RefSeq & LTEE inputs + SHA-256 manifest.json
├── scripts/
│   ├── run_polb_oqs_aging_pipeline.py       # Modules 1–4: Davies-GKSL, Eckart, POLB CTMC, 12D CISS, 5-env budget
│   ├── run_dna_circuit_and_ltee_module5.py  # Module 5: Sequence-resolved GKSL circuits, S0–S7 ablation, E. coli LTEE
│   ├── generate_figures.py                  # Publication figures (Main Figs. 1–5 & Supp. Figs. S1–S2, PNG + SVG)
│   └── verify_reproducibility.py            # Automated integrity, 19/19 checks, CRY1 audit, and figure verifier
├── cry1_validation/                 # Independent zero-refit out-of-sample human CRY1 validation script & outputs
├── data/                            # 13 curated CSV tables (m1–m5) + polb_oqs_master_summary.json
├── figures/                         # High-resolution PNG (300 dpi) and vector SVG publication figures
└── manuscript/                      # Nature Communications submission package (Main PDF, SI PDF, TeX, BibTeX,
                                     # Cover Letter, Pre-Submission Audit Report, and 16 Supplementary Data files)
```

---

## Installation & One-Command Full Reproduction

All simulations run **100% offline** from SHA-256-verified bundled inputs (`inputs/manifest.json`) with fixed `SEED = 20261225` and reproduce every table and figure bit-for-bit (`max_diff = 0.00e+00`).

### 1. Environment Setup (Python $\ge$ 3.10; verified on Python 3.12)

```bash
git clone https://github.com/nahuelaquiles/dna-oqs-timeflow-clock.git
cd dna-oqs-timeflow-clock
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Complete Pipeline & Automated Certification (One Command)

Using **GNU Make**:
```bash
make all
```
Or using the standalone shell script:
```bash
./reproduce_all.sh
```

Both commands execute:
1. `scripts/run_polb_oqs_aging_pipeline.py` (Modules 1–4)
2. `scripts/run_dna_circuit_and_ltee_module5.py` (Module 5 + *E. coli* LTEE)
3. `cry1_validation/run_cry1_full_test.py` (Out-of-sample zero-refit *CRY1* audit)
4. `scripts/generate_figures.py` (Main Figures 1–5 & Supplementary Figures S1–S2, PNG + SVG)
5. `scripts/verify_reproducibility.py` (SHA-256 manifest, 16 CSV schemas, **19/19** internal checks, *CRY1* conservation checks, and 14 figure files)

Expected final output:
```text
[OK] Reproducibility verification PASSED: 16 CSV tables, 19/19 internal certification checks, CRY1 zero-refit checks, and 14 publication figures (PNG+SVG).
```

---

## Citation

If you use this codebase, datasets, or methodology, please cite:

> Garcia, N. A. (2026). *Open-quantum DNA circuits transduce thermodynamic, planetary, and cosmic time into somatic mutations.* GitHub repository: `https://github.com/nahuelaquiles/dna-oqs-timeflow-clock` (Release `v1.0.0`).

---

## Licensing

- **Code (`scripts/`, `cry1_validation/*.py`, `Makefile`, `reproduce_all.sh`):** [MIT License](LICENSE)
- **Curated Data, Figures, and Documentation (`data/`, `figures/`, `manuscript/`):** [CC-BY-4.0](LICENSE-DATA)
