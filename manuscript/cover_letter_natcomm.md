# Cover Letter — *Nature Communications* (v2.0.0)

**Date:** December 26, 2026  
**To:** The Editorial Board, *Nature Communications*  
**From:** Nahuel Aquiles Garcia  
GECORP, Av. Juan Manuel de Rosas 899, San Miguel del Monte, Buenos Aires, Argentina  
Department of Clinical Biochemistry, Aalborg University Hospital, Aalborg, Denmark  
Email: gecorpinfo@gmail.com | ORCID: 0000-0001-6903-9972  
**Manuscript Title:** *Open-quantum kinetics and thermal hole transport predict human DNA oxidation hotspots and mutagenesis*

---

Dear Editors of *Nature Communications*,

I am pleased to submit my sole-authored original research article, *"Open-quantum kinetics and thermal hole transport predict human DNA oxidation hotspots and mutagenesis,"* for consideration as a Research Article in *Nature Communications*.

## Scientific Question and Key Advances

Even in post-mitotic human cortical neurons that never divide after birth, somatic single-nucleotide variants (sSNVs) accumulate linearly across life (~16.0 sSNVs/yr atop a developmental birth intercept of ~107 sSNVs, dominated by mutational signature SBS5 at ~14.5 sSNVs/yr). While recent work by Spisak, de Manuel, and Przeworski (*Nature*, 2026) demonstrates that collateral mutagenesis during error-prone resynthesis funnels diverse DNA damage classes into SBS5, two concrete biophysical questions remain open: (i) whether microscopic proton-transfer kinetic isotope effects inside the base-excision repair (BER) polymerase POLB can survive active-site kinetic competition and solvent-viscosity confounding into an experimentally testable fidelity signature, and (ii) whether thermally equilibrated, finite-range charge transport along pi-stacked human DNA duplexes predicts real single-nucleotide oxidative lesion (8-oxoG) hotspots beyond local sequence rules and normalized trapping rates.

In this manuscript, I formulate, mathematically stress-test, and empirically benchmark an offline-reproducible open-quantum-system (OQS) framework spanning three physical tiers without invoking fragile warm quantum coherence:

1. **Zero-refit empirical discrimination on human HAP1 chromosome 22 single-nucleotide 8-oxoG-seq (`GSE272366`):** Upgrading the sequence-resolved pi-stack charge-transport solver to a strictly reverse-complement-symmetric, eigenbasis Kubo–Martin–Schwinger (KMS) Davies–GKSL engine at 310.15 K (reverse-complement symmetry error <= 3.20e-14) and evaluating it zero-refit on 525,796 endogenous 8-oxoG calls from human HAP1 Click-code-seq (`GSE272366`, three replicates) demonstrates statistically significant discrimination across four strictly matched case–control cohorts (same 5 kb genomic bin + exact 3-mer, exact 3-mer + exact 41 bp GC, and exact 5-mer; concordance 0.588–0.640 in 3/3 replicates), outperforming zero-transport rate-normalized (`RateNorm`, +0.018 to +0.044), infinite-range global Boltzmann (`Boltzmann_Eq`, +0.027 to +0.059), classical hopping, and high-temperature Haken–Strobl nulls. Simultaneously, `GSE272366` replicates strong 5'-GG over 3'-GG oxidation polarity (OR = 1.726, p = 1.69e-60) and cellular G4 motif oxidation depletion (OR = 0.369, p = 8.02e-17; An et al., *NAR* 2021), and reveals a clean lesion-versus-fixation dissociation when contrasted with 30,877 *Escherichia coli* LTEE substitutions (where local `RateNorm` AUROC = 0.667 beats `Davies_GKSL` 0.557).
2. **Exact Choi separability bounds, absorbing-chain POLB microtiming, and viscosity controls:** Solving the Davies–GKSL master equation at 310.15 K separates ultrafast coherence 1/3-decay (0.11 ps) and the exact Choi positive-partial-transpose (PPT) separability lower bound (1.25–2.49 ps) by eight orders of magnitude from POLB G:T tautomer sojourns (0.325 ms). An exact absorbing-chain CTMC allowing repeated T <-> W transitions maps how active-site kinetic lock transmits a 3.53x microscopic proton-transfer KIE into macroscopic misincorporation (1.006x, 1.134x, 1.630x), shows that iso-viscous H2O viscogen controls cleanly remove the 1.23x D2O viscosity confounder, and bounds POLB/BER as a nested partial rate-budget magnitude (15.7%–28.8% of empirical neuronal SBS5; 26.1% of 16.0 sSNVs/yr total) rather than claiming a standalone 96-trinucleotide signature attribution.
3. **Strict environmental sensitivity boundaries and powered benchtop falsification:** Factorial circadian decomposition reveals that 92.64% of modeled age-90 BER escalation arises from editing-capacity decline rather than phase drift alone (5.30%). Exact 12D 14N CISS–Haberkorn–GKSL simulations show that 50 uT polarity shifts (-6.82 pp oriented at 75 deg) vanish identically under 3D isotropic orientation averaging (2.78e-15 pp; hypomagnetic shift attenuated 114-fold to -0.035 pp), restricting geomagnetic CISS to aligned scaffolds. Space-radiation substitutions and separate ID8 indels are derived directly from absorbed doses (MSL/RAD Mars cruise 0.481 mGy/d; finite 1-yr ISS +0.94%–1.04% and 1,000-d Mars +4.53%–5.13% whole-life budgets). A powered experimental matrix (90% power, alpha = 0.01) incorporating real-world sequencing losses identifies immediate benchtop tests: cell-free POLB H2O/D2O + viscogen duplex sequencing (0.00085–0.0142 Gb assay-adjusted/arm) and targeted *MYC* WT vs. G29T Click-code-seq.

## Fit for *Nature Communications*, Reproducibility, and Editorial Disclosures

By pairing a zero-refit human genomics validation against competing physical and null models with exact channel-separability, orientation-averaging, and solvent-viscosity bounds, this study offers a rigorous, falsifiable bridge across open quantum thermodynamics, DNA repair enzymology, oxidative genomics, and space radiobiology well suited to the multidisciplinary readership of *Nature Communications*.

All 21 curated Supplementary Data tables (bundled in a 21-sheet Excel workbook with zero cell formulas), all 8 publication figure pairs (Main Figures 1–6 and Supplementary Figures S1–S2), and 21/21 automated verification checks (plus the zero-refit human *CRY1* audit) reproduce deterministically (`SEED = 20261225`) from 18 SHA-256-verified offline inputs via a single command in the public repository https://github.com/nahuelaquiles/dna-oqs-timeflow-clock (release `v2.0.0`; scale-aware verification tolerances `rtol=1e-9`, `atol=1e-10`). In full compliance with *Nature Communications* policies, I disclose in the Methods and Acknowledgements that AI coding and auditing assistants were used during independent mathematical stress-testing, code refactoring, reproducibility verification, and manuscript editing under my direct scientific supervision, and that I independently verified every derivation, script, dataset, and numerical claim. This manuscript is original, unpublished, and not under consideration elsewhere, and I declare no competing interests.

## Suggested Reviewers

- **Oxidative DNA chemistry and single-nucleotide lesion mapping:** Shana J. Sturla (ETH Zurich), Vakil Takhaveev (ETH Zurich), or Cynthia J. Burrows (University of Utah).
- **Open quantum biology and proton-transfer enzymology:** Hashim M. Al-Hashimi (Columbia University), Marco Sacchi (University of Surrey), or Gabriel T. Landi (University of Rochester).
- **Somatic mutagenesis and spin chemistry:** Christopher A. Walsh (Boston Children's Hospital / Harvard Medical School), Molly Przeworski (Columbia University), Peter J. Hore (University of Oxford), or Thomas P. Fay (UC Berkeley).

Thank you for your time and editorial consideration.

Sincerely,

**Nahuel Aquiles Garcia**  
GECORP, San Miguel del Monte, Buenos Aires, Argentina  
Department of Clinical Biochemistry, Aalborg University Hospital, Aalborg, Denmark  
gecorpinfo@gmail.com | ORCID: 0000-0001-6903-9972
